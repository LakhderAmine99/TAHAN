from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import HeteroData

from hgnn.datasets.base import LinkPredictionDataset
from hgnn.training.metrics import hgb_mrr, roc_auc


def _adjacency(pos: torch.Tensor, n_src: int, n_dst: int, symmetric: bool) -> sp.csr_matrix:
    s, d = pos[0].numpy(), pos[1].numpy()
    a = sp.csr_matrix((np.ones(s.size, dtype=np.float32), (s, d)), shape=(n_src, n_dst))
    if symmetric:
        a = a + a.T
    a.sum_duplicates()
    a.data[:] = 1.0
    return a


def two_hop_candidates(pos: torch.Tensor, n_src: int, n_dst: int,
                       symmetric: bool) -> sp.csr_matrix:
    a = _adjacency(pos, n_src, n_dst, symmetric)
    reach = a @ a if symmetric else (a @ a.T) @ a
    reach = reach.tocsr()
    reach.data[:] = 1.0
    reach = reach - reach.multiply(a)
    if symmetric:
        reach.setdiag(0)
    reach.eliminate_zeros()
    return reach.tocsr()


def sample_negatives(src: np.ndarray, candidates: sp.csr_matrix, n_dst: int,
                     positive_keys: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    start = candidates.indptr[src]
    deg = candidates.indptr[src + 1] - start
    dst = rng.integers(0, n_dst, size=src.size)
    has = deg > 0
    offs = (rng.random(int(has.sum())) * deg[has]).astype(np.int64)
    dst[has] = candidates.indices[start[has] + offs]
    for _ in range(10):
        bad = np.isin(src.astype(np.int64) * n_dst + dst, positive_keys)
        if not bad.any():
            break
        dst[bad] = rng.integers(0, n_dst, size=int(bad.sum()))
    return dst


def _keys(pos: torch.Tensor, n_dst: int, symmetric: bool) -> np.ndarray:
    s, d = pos[0].numpy().astype(np.int64), pos[1].numpy().astype(np.int64)
    keys = s * n_dst + d
    if symmetric:
        keys = np.concatenate([keys, d * n_dst + s])
    return np.unique(keys)


def _remove_pairs(pos: torch.Tensor, remove: torch.Tensor, n_dst: int,
                  symmetric: bool) -> torch.Tensor:
    keep = ~np.isin(pos[0].numpy().astype(np.int64) * n_dst + pos[1].numpy(),
                    _keys(remove, n_dst, symmetric))
    return pos[:, torch.from_numpy(keep)]


@dataclass
class LinkData:
    graph: HeteroData
    train_pos: torch.Tensor
    val_pairs: Tuple[torch.Tensor, torch.Tensor, np.ndarray]
    test_pairs: Tuple[torch.Tensor, torch.Tensor, np.ndarray]
    train_cand: sp.csr_matrix
    all_keys: np.ndarray
    rng: np.random.Generator
    n_dst: int
    roots: List[str]
    metapaths: Dict[str, list]

    def train_negatives(self) -> torch.Tensor:
        return torch.from_numpy(sample_negatives(self.train_pos[0].numpy(), self.train_cand,
                                                 self.n_dst, self.all_keys, self.rng))


def _pairs(pos, neg_dst):
    s = np.concatenate([pos[0].numpy(), pos[0].numpy()])
    d = np.concatenate([pos[1].numpy(), neg_dst])
    y = np.concatenate([np.ones(pos.size(1)), np.zeros(neg_dst.size)])
    return torch.from_numpy(s), torch.from_numpy(d), y


def prepare_link_data(cfg: dict, ds: LinkPredictionDataset, seed: int,
                      log: Callable[[str], None] = print) -> LinkData:
    lp_cfg = cfg['link_prediction']
    src_t, dst_t = ds.target
    n_src, n_dst = ds.num_nodes[src_t], ds.num_nodes[dst_t]
    sym = ds.symmetric

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(ds.train_pos.size(1), generator=gen)
    n_val = int(lp_cfg['val_ratio'] * ds.train_pos.size(1))
    val_pos = ds.train_pos[:, perm[:n_val]]
    train_pos = _remove_pairs(ds.train_pos[:, perm[n_val:]], val_pos, n_dst, sym)
    graph = ds.graph.clone()
    fwd, rev = ds.target_edge_types
    graph[fwd].edge_index = train_pos
    graph[rev].edge_index = train_pos.flip(0)
    log(f'  links: train {train_pos.size(1):,}, val {val_pos.size(1):,}, '
        f'test {ds.test_pos.size(1):,}')

    all_keys = _keys(torch.cat([ds.train_pos, ds.test_pos], 1), n_dst, sym)
    full_cand = two_hop_candidates(ds.train_pos, n_src, n_dst, sym)
    test_rng = np.random.default_rng(lp_cfg['negative_seed'])
    test_neg = sample_negatives(ds.test_pos[0].numpy(), full_cand, n_dst, all_keys, test_rng)
    train_cand = two_hop_candidates(train_pos, n_src, n_dst, sym)
    rng = np.random.default_rng(seed)
    val_neg = sample_negatives(val_pos[0].numpy(), train_cand, n_dst, all_keys, rng)

    metapaths = cfg['neighborhood']['metapaths']
    if not isinstance(metapaths, dict):
        metapaths = {src_t: metapaths}
    roots = [src_t] if sym else [src_t, dst_t]
    return LinkData(graph=graph, train_pos=train_pos, val_pairs=_pairs(val_pos, val_neg),
                    test_pairs=_pairs(ds.test_pos, test_neg), train_cand=train_cand,
                    all_keys=all_keys, rng=rng, n_dst=n_dst, roots=roots,
                    metapaths=metapaths)


def score_pairs(score: np.ndarray, pairs) -> Dict[str, float]:
    s, _, y = pairs
    return {'roc_auc': roc_auc(y, score), 'mrr': hgb_mrr(s.numpy(), score, y)}
