import time
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import HeteroData

from hgnn.transforms.metapath import (MetaPath, TypePair, metapath_name, parse_metapath,
                                      relation_matrix)
from hgnn.transforms.transform import BaseTransform

TAHAN_REL = 'tahan'


def bernoulli_sample(mat: sp.csr_matrix, k_max: Optional[int],
                     rng: np.random.Generator) -> sp.csr_matrix:
    mat = mat.tocsr()
    mat.sum_duplicates()
    if k_max is None:
        out = mat.copy()
        out.data = np.ones_like(out.data, dtype=np.float32)
        return out
    if k_max <= 0:
        raise ValueError('k_max must be positive')
    deg = np.diff(mat.indptr)
    prob_row = np.minimum(1.0, k_max / np.maximum(deg, 1))
    prob = np.repeat(prob_row, deg)
    keep = rng.random(mat.nnz) < prob
    row_ids = np.repeat(np.arange(mat.shape[0]), deg)
    counts = np.bincount(row_ids[keep], minlength=mat.shape[0])
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(mat.indptr.dtype)
    return sp.csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.float32), mat.indices[keep], indptr),
        shape=mat.shape)


def _binarize(mat: sp.csr_matrix) -> sp.csr_matrix:
    mat = mat.tocsr()
    mat.sum_duplicates()
    mat.eliminate_zeros()
    mat.data = np.ones_like(mat.data, dtype=np.float32)
    return mat


def _blocked_product(acc: sp.csr_matrix, rel: sp.csr_matrix, block_size: int,
                     step_budget: Optional[int],
                     rng: np.random.Generator) -> sp.csr_matrix:
    blocks = []
    n = acc.shape[0]
    for start in range(0, n, block_size):
        prod = _binarize(acc[start:start + block_size] @ rel)
        if step_budget is not None:
            prod = bernoulli_sample(prod, step_budget, rng)
        blocks.append(prod)
    if not blocks:
        return sp.csr_matrix((0, rel.shape[1]), dtype=np.float32)
    return sp.vstack(blocks, format='csr')


class TypedNeighborhood:
    def __init__(self, target_type: str, adj: Dict[str, sp.csr_matrix]):
        self.target_type = target_type
        self.adj = OrderedDict(sorted(adj.items()))
        self._cache: Dict[str, dict] = {}

    @property
    def neighbor_types(self) -> List[str]:
        return list(self.adj.keys())

    @property
    def num_targets(self) -> int:
        return next(iter(self.adj.values())).shape[0]

    def num_pairs(self) -> Dict[str, int]:
        return {t: int(a.nnz) for t, a in self.adj.items()}

    def total_pairs(self) -> int:
        return int(sum(a.nnz for a in self.adj.values()))

    def used_nodes(self) -> Dict[str, np.ndarray]:
        used: Dict[str, List[np.ndarray]] = {}
        for t, a in self.adj.items():
            used.setdefault(t, []).append(np.unique(a.indices))
        return {t: np.unique(np.concatenate(v)) for t, v in used.items()}

    def edge_index(self, neighbor_type: str) -> torch.Tensor:
        coo = self.adj[neighbor_type].tocoo()
        return torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))

    def to_hetero_data(self, data: HeteroData) -> HeteroData:
        for t in self.adj:
            data[(self.target_type, TAHAN_REL, t)].edge_index = self.edge_index(t)
        return data

    def batch(self, target_ids, cache_key: Optional[str] = None) -> dict:
        if cache_key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        if isinstance(target_ids, torch.Tensor):
            target_ids = target_ids.cpu().numpy()
        target_ids = np.asarray(target_ids, dtype=np.int64)
        edges = {}
        for t, a in self.adj.items():
            sub = a[target_ids].tocoo()
            nbr_ids, col = np.unique(sub.col, return_inverse=True)
            ei = torch.from_numpy(np.vstack([sub.row, col.reshape(-1)]).astype(np.int64))
            edges[t] = (ei, torch.from_numpy(nbr_ids.astype(np.int64)))
        out = {'target_ids': torch.from_numpy(target_ids), 'edges': edges}
        if cache_key is not None:
            self._cache[cache_key] = out
        return out


class MetaPathTransform(BaseTransform):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        metapaths: Sequence[MetaPath],
        max_sampled_neighbors: Optional[int],
        drop_original_edge_types: bool = False,
        with_direct_neighbors: bool = True,
        target_index: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sample_intermediate: bool = False,
        step_budget: Optional[int] = None,
        block_size: int = 10000,
        seed: Optional[int] = None,
        verbose: bool = False,
        keep_merged: bool = False,
    ) -> None:
        super().__init__()
        self.metapaths = [parse_metapath(mp) for mp in metapaths]
        self.metapath_names = [metapath_name(mp) for mp in metapaths]
        self.max_sampled_neighbors = max_sampled_neighbors
        self.drop_original_edge_types = drop_original_edge_types
        self.with_direct_neighbors = with_direct_neighbors
        if isinstance(target_index, torch.Tensor):
            target_index = target_index.cpu().numpy()
        self.target_index = (None if target_index is None
                             else np.unique(np.asarray(target_index, dtype=np.int64)))
        self.sample_intermediate = sample_intermediate
        self.step_budget = (step_budget if step_budget is not None
                            else max_sampled_neighbors)
        self.block_size = int(block_size)
        self.seed = seed
        self.verbose = verbose
        self.keep_merged = keep_merged
        self.merged: Dict[TypePair, sp.csr_matrix] = {}
        self.stats: dict = {}

        heads = {self._head(mp) for mp in self.metapaths}
        if self.target_index is not None and len(heads) > 1:
            raise ValueError('target_index requires all metapaths to start at '
                             f'the same node type, got {sorted(heads)}')

    @staticmethod
    def _head(steps) -> str:
        return steps[0][0]

    @staticmethod
    def _tail(step) -> str:
        return step[-1]

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def neighborhoods(self, data: HeteroData) -> Dict[str, TypedNeighborhood]:
        rng = np.random.default_rng(self.seed)
        t0 = time.perf_counter()
        step_budget = self.step_budget if self.sample_intermediate else None
        relations: Dict[tuple, sp.csr_matrix] = {}

        def rel(step):
            if step not in relations:
                relations[step] = relation_matrix(data, step)
            return relations[step]

        merged: Dict[TypePair, sp.csr_matrix] = OrderedDict()
        rows_of: Dict[str, Optional[np.ndarray]] = {}
        prefix_stats = []

        for name, steps in zip(self.metapath_names, self.metapaths):
            head = self._head(steps)
            rows = self.target_index
            rows_of[head] = rows
            first = rel(steps[0])
            acc = first if rows is None else first[rows]
            acc = _binarize(acc)
            if step_budget is not None:
                acc = bernoulli_sample(acc, step_budget, rng)
            for k, step in enumerate(steps):
                if k > 0:
                    acc = _blocked_product(acc, rel(step), self.block_size,
                                           step_budget, rng)
                if k == 0 and not self.with_direct_neighbors:
                    continue
                pair = (head, self._tail(step))
                merged[pair] = merged[pair] + acc if pair in merged else acc.copy()
                prefix_stats.append({'metapath': name, 'length': k + 1,
                                     'pair': pair, 'nnz': int(acc.nnz)})
                self._log(f'  prefix {name}[:{k + 2}] {pair}: nnz {acc.nnz:,}')
        t_construct = time.perf_counter() - t0

        out: Dict[str, Dict[str, sp.csr_matrix]] = {}
        merged_nnz, sampled_nnz = {}, {}
        self.merged = {}
        for (head, tail), w in merged.items():
            w.sum_duplicates()
            merged_nnz[f'{head}->{tail}'] = int(w.nnz)
            if self.keep_merged:
                rows = rows_of[head]
                self.merged[(head, tail)] = (w if rows is None else
                                             _expand_rows(w, rows, data[head].num_nodes))
            a = bernoulli_sample(w, self.max_sampled_neighbors, rng)
            rows = rows_of[head]
            if rows is not None:
                a = _expand_rows(a, rows, data[head].num_nodes)
            sampled_nnz[f'{head}->{tail}'] = int(a.nnz)
            out.setdefault(head, {})[tail] = a
            self._log(f'  {head}->{tail}: merged nnz {w.nnz:,}, '
                      f'sampled nnz {a.nnz:,} (K_max={self.max_sampled_neighbors})')

        self.stats = {
            'metapaths': self.metapath_names,
            'k_max': self.max_sampled_neighbors,
            'sample_intermediate': self.sample_intermediate,
            'num_target_rows': (None if self.target_index is None
                                else int(self.target_index.size)),
            'prefixes': prefix_stats,
            'merged_nnz': merged_nnz,
            'sampled_nnz': sampled_nnz,
            'total_sampled_pairs': int(sum(sampled_nnz.values())),
            'seconds_construct_merge': t_construct,
            'seconds_total': time.perf_counter() - t0,
        }
        return {head: TypedNeighborhood(head, adj) for head, adj in out.items()}

    def transform(self, data: HeteroData) -> HeteroData:
        neighborhoods = self.neighborhoods(data)
        data = data.clone()
        if self.drop_original_edge_types:
            for et in list(data.edge_types):
                del data[et]
        for nb in neighborhoods.values():
            nb.to_hetero_data(data)
        return data


def _expand_rows(mat: sp.csr_matrix, rows: np.ndarray, n_rows: int) -> sp.csr_matrix:
    counts = np.zeros(n_rows, dtype=np.int64)
    counts[rows] = np.diff(mat.indptr)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    return sp.csr_matrix((mat.data, mat.indices, indptr),
                         shape=(n_rows, mat.shape[1]))
