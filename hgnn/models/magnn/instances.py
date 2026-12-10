from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from hgnn.transforms.metapath import parse_metapath, relation_matrix


@dataclass
class MetapathInstances:
    name: str
    nodes: Tensor
    owner: Tensor
    ptr: Tensor
    etypes: List[Optional[int]]

    def select(self, targets: Tensor):
        start, end = self.ptr[targets], self.ptr[targets + 1]
        counts = end - start
        local = torch.repeat_interleave(torch.arange(targets.numel(), device=targets.device),
                                        counts)
        offs = torch.arange(int(counts.sum()), device=targets.device) - \
            torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        rows = torch.repeat_interleave(start, counts) + offs
        return self.nodes[rows], local


def metapath_types(metapath) -> List[str]:
    steps = parse_metapath(metapath)
    return [steps[0][0]] + [b for _, b in steps]


def base_relations(graph: HeteroData) -> List[tuple]:
    return [et for et in graph.edge_types if not et[1].startswith('rev_')]


def rotate_etype(graph: HeteroData, src: str, dst: str) -> Optional[int]:
    base = base_relations(graph)
    for k, (s, r, d) in enumerate(base):
        if s == src and d == dst:
            return 2 * k
    for s, r, d in graph.edge_types:
        if s == src and d == dst and r.startswith('rev_'):
            fwd = (dst, r[4:], src)
            if fwd in base:
                return 2 * base.index(fwd) + 1
    return None


def _expand(paths: np.ndarray, owner: np.ndarray, mat):
    last = paths[:, -1]
    deg = np.diff(mat.indptr)[last]
    rep = np.repeat(np.arange(len(paths)), deg)
    offs = np.arange(int(deg.sum())) - np.repeat(np.cumsum(deg) - deg, deg)
    nb = mat.indices[np.repeat(mat.indptr[last], deg) + offs]
    return np.hstack([paths[rep], nb[:, None]]), owner[rep]


def _sample(paths: np.ndarray, owner: np.ndarray, n_owner: int, samples: Optional[int],
            rng: np.random.Generator):
    if samples is None:
        return paths, owner
    keep = []
    order = np.argsort(owner, kind='stable')
    bounds = np.searchsorted(owner[order], np.arange(n_owner + 1))
    for o in range(n_owner):
        rows = order[bounds[o]:bounds[o + 1]]
        if len(rows) <= samples:
            keep.append(rows)
            continue
        ends = paths[rows, -1]
        _, inv, counts = np.unique(ends, return_inverse=True, return_counts=True)
        p = counts[inv] ** 0.75 / counts[inv]
        keep.append(np.sort(rng.choice(rows, samples, replace=False, p=p / p.sum())))
    rows = np.concatenate(keep) if keep else np.zeros(0, dtype=np.int64)
    return paths[rows], owner[rows]


# pylint: disable=too-many-locals
def enumerate_instances(graph: HeteroData, metapath, offsets: Dict[str, int],
                        samples: Optional[int], seed: int, chunk: int = 128,
                        name: Optional[str] = None) -> MetapathInstances:
    types = metapath_types(metapath)
    root = types[0]
    mats = [relation_matrix(graph, step).tocsr() for step in parse_metapath(metapath)]
    n_root = int(graph[root].num_nodes)
    rng = np.random.default_rng(seed)
    all_paths, all_owner = [], []
    for start in range(0, n_root, chunk):
        targets = np.arange(start, min(start + chunk, n_root))
        paths = targets[:, None].astype(np.int64)
        owner = np.arange(len(targets))
        for mat in mats:
            paths, owner = _expand(paths, owner, mat)
        paths, owner = _sample(paths, owner, len(targets), samples, rng)
        all_paths.append(paths)
        all_owner.append(owner + start)
    paths = np.concatenate(all_paths) if all_paths else np.zeros((0, len(types)), np.int64)
    owner = np.concatenate(all_owner) if all_owner else np.zeros(0, np.int64)
    order = np.argsort(owner, kind='stable')
    paths, owner = paths[order], owner[order]
    shift = np.array([offsets[t] for t in types], dtype=np.int64)
    nodes = (paths + shift)[:, ::-1].copy()
    ptr = np.searchsorted(owner, np.arange(n_root + 1))
    rev = types[::-1]
    etypes = [rotate_etype(graph, rev[i], rev[i + 1]) for i in range(len(rev) - 1)]
    return MetapathInstances(name=name or '-'.join(types),
                             nodes=torch.from_numpy(nodes),
                             owner=torch.from_numpy(owner),
                             ptr=torch.from_numpy(ptr.astype(np.int64)),
                             etypes=etypes)


def path_position_counts(graph: HeteroData, metapaths: Sequence, offsets: Dict[str, int],
                         num_nodes: int, positions: Optional[int] = None) -> np.ndarray:
    count = np.zeros(num_nodes, dtype=np.float64)
    for mp in metapaths:
        types = metapath_types(mp)
        mats = [relation_matrix(graph, step).tocsr().astype(np.float64)
                for step in parse_metapath(mp)]
        fwd = [np.ones(int(graph[types[0]].num_nodes))]
        for m in mats:
            fwd.append(m.T @ fwd[-1])
        bwd = [np.ones(int(graph[types[-1]].num_nodes))]
        for m in reversed(mats):
            bwd.append(m @ bwd[-1])
        bwd = bwd[::-1]
        limit = len(types) if positions is None else min(positions, len(types))
        for k in range(limit):
            start = offsets[types[k]]
            count[start:start + len(fwd[k])] += fwd[k] * bwd[k]
    return count
