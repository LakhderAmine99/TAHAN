import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from hgnn.transforms.metapath import metapath_name, parse_metapath, relation_matrix


@dataclass
class BaselineContext:
    task: str
    graph: HeteroData
    features: Dict[str, Tensor]
    num_nodes: Dict[str, int]
    roots: List[str]
    metapaths: Dict[str, list]
    params: dict
    num_classes: Optional[int] = None
    labels: Optional[Tensor] = None
    train_index: Optional[Tensor] = None
    seed: int = 0
    device: torch.device = field(default_factory=lambda: torch.device('cpu'))

    @property
    def target_type(self) -> str:
        return self.roots[0]

    @property
    def node_types(self) -> List[str]:
        return list(self.graph.node_types)

    @property
    def edge_types(self) -> List[tuple]:
        return list(self.graph.edge_types)

    @property
    def node_classification(self) -> bool:
        return self.task == 'node_classification'

    def in_dim(self, node_type: str) -> int:
        x = self.features.get(node_type)
        return int(x.size(-1)) if x is not None else int(self.num_nodes[node_type])


class BaselineModel(nn.Module):
    self_supervised = False

    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__()
        self.task = ctx.task
        self.roots = list(ctx.roots)
        self.target_type = ctx.target_type

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        raise NotImplementedError

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        raise NotImplementedError

    def node_embeddings(self) -> Dict[str, Tensor]:
        raise NotImplementedError

    def classification_loss(self, index: Tensor, labels: Tensor) -> Tensor:
        return nn.functional.cross_entropy(self.logits(index), labels)

    def ssl_batches(self):
        yield None

    def ssl_loss(self, batch=None) -> Tensor:
        raise NotImplementedError

    def link_loss(self, src: Tensor, dst: Tensor, neg: Tensor, score) -> Optional[Tensor]:
        return None

    def build_decoder(self, name: str, channels: int) -> Optional[nn.Module]:
        return None

    def on_epoch_start(self, epoch: int, optimizer=None) -> None:
        pass

    def parameter_groups(self, train_cfg: dict) -> List[dict]:
        return [{'params': [p for p in self.parameters() if p.requires_grad],
                 'lr': train_cfg['lr'], 'weight_decay': train_cfg['weight_decay']}]


def select(out: Tensor, index: Optional[Tensor]) -> Tensor:
    return out if index is None else out[index]


class OneHotLinear(nn.Module):
    def __init__(self, num_nodes: int, out_channels: int, gain: float = 1.414,
                 bias: bool = True, init: str = 'xavier') -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_nodes, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        if init == 'xavier':
            std = gain * math.sqrt(2.0 / (num_nodes + out_channels))
            nn.init.normal_(self.weight, 0.0, std)
        else:
            bound = 1.0 / math.sqrt(num_nodes)
            nn.init.uniform_(self.weight, -bound, bound)
            if self.bias is not None:
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, index: Optional[Tensor] = None) -> Tensor:
        out = self.weight if index is None else self.weight[index]
        return out + self.bias if self.bias is not None else out


class TypeInput(nn.Module):
    def __init__(self, ctx: BaselineContext, out_channels: int,
                 types: Optional[Sequence[str]] = None, gain: float = 1.414,
                 bias: bool = True, init: str = 'xavier') -> None:
        super().__init__()
        self.types = list(types or ctx.node_types)
        self.out_channels = out_channels
        self.proj = nn.ModuleDict()
        for t in self.types:
            x = ctx.features.get(t)
            if x is not None:
                self.register_buffer(f'x_{t}', x.float(), persistent=False)
                lin = nn.Linear(x.size(-1), out_channels, bias=bias)
                if init == 'xavier':
                    nn.init.xavier_normal_(lin.weight, gain=gain)
                    if bias:
                        nn.init.zeros_(lin.bias)
                self.proj[t] = lin
            else:
                self.proj[t] = OneHotLinear(ctx.num_nodes[t], out_channels, gain, bias, init)

    def has_features(self, node_type: str) -> bool:
        return hasattr(self, f'x_{node_type}')

    def raw(self, node_type: str) -> Optional[Tensor]:
        return getattr(self, f'x_{node_type}', None)

    def forward_type(self, node_type: str, index: Optional[Tensor] = None) -> Tensor:
        mod = self.proj[node_type]
        if isinstance(mod, OneHotLinear):
            return mod(index)
        x = getattr(self, f'x_{node_type}')
        return mod(x if index is None else x[index])

    def forward(self) -> Dict[str, Tensor]:
        return {t: self.forward_type(t) for t in self.types}


@dataclass
class CollapsedGraph:
    order: List[str]
    offsets: Dict[str, int]
    sizes: Dict[str, int]
    edge_index: Tensor
    edge_type: Tensor
    relations: List[tuple]

    @property
    def num_nodes(self) -> int:
        return int(sum(self.sizes.values()))

    @property
    def num_edge_types(self) -> int:
        return len(self.relations) + 1

    def slice(self, h: Tensor, node_type: str) -> Tensor:
        start = self.offsets[node_type]
        return h[start:start + self.sizes[node_type]]

    def global_index(self, node_type: str, index: Optional[Tensor] = None) -> Tensor:
        start = self.offsets[node_type]
        if index is None:
            return torch.arange(start, start + self.sizes[node_type])
        return index + start

    def split(self, h: Tensor) -> Dict[str, Tensor]:
        return {t: self.slice(h, t) for t in self.order}


def collapse(graph: HeteroData, self_loops: bool = True,
             order: Optional[Sequence[str]] = None) -> CollapsedGraph:
    order = list(order or graph.node_types)
    offsets, sizes, n = {}, {}, 0
    for t in order:
        offsets[t], sizes[t] = n, int(graph[t].num_nodes)
        n += sizes[t]
    relations = list(graph.edge_types)
    keys, types = [], []
    for k, (s, r, d) in enumerate(relations):
        ei = graph[(s, r, d)].edge_index
        src = ei[0].long() + offsets[s]
        dst = ei[1].long() + offsets[d]
        keep = src != dst
        keys.append(src[keep] * n + dst[keep])
        types.append(torch.full((int(keep.sum()),), k, dtype=torch.long))
    key = torch.cat(keys) if keys else torch.zeros(0, dtype=torch.long)
    etype = torch.cat(types) if types else torch.zeros(0, dtype=torch.long)
    key, first = _unique_first(key)
    etype = etype[first]
    if self_loops:
        loops = torch.arange(n, dtype=torch.long)
        key = torch.cat([key, loops * n + loops])
        etype = torch.cat([etype, torch.full((n,), len(relations), dtype=torch.long)])
    edge_index = torch.stack([key // n, key % n])
    return CollapsedGraph(order, offsets, sizes, edge_index, etype, relations)


def _unique_first(key: Tensor) -> Tuple[Tensor, Tensor]:
    if key.numel() == 0:
        return key, torch.zeros(0, dtype=torch.long)
    sorted_key, perm = torch.sort(key, stable=True)
    keep = torch.ones_like(sorted_key, dtype=torch.bool)
    keep[1:] = sorted_key[1:] != sorted_key[:-1]
    return sorted_key[keep], perm[keep]


def sparse_tensor(edge_index: Tensor, values: Tensor, size: Tuple[int, int]) -> Tensor:
    return torch.sparse_coo_tensor(edge_index, values, size).coalesce().to_sparse_csr()


def gcn_norm_adjacency(edge_index: Tensor, num_nodes: int) -> Tensor:
    row, col = edge_index[1], edge_index[0]
    deg = torch.zeros(num_nodes).scatter_add_(0, row, torch.ones(row.numel()))
    dinv = deg.clamp(min=1).pow(-0.5)
    values = dinv[row] * dinv[col]
    return sparse_tensor(torch.stack([row, col]), values, (num_nodes, num_nodes))


def metapath_matrix(graph: HeteroData, metapath, binary: bool = True) -> sp.csr_matrix:
    steps = parse_metapath(metapath)
    acc = relation_matrix(graph, steps[0]).astype(np.float32)
    for step in steps[1:]:
        acc = (acc @ relation_matrix(graph, step).astype(np.float32)).tocsr()
        if binary:
            acc.data[:] = 1.0
    acc.sum_duplicates()
    return acc.tocsr()


def metapath_edge_index(graph: HeteroData, metapath) -> Tensor:
    coo = metapath_matrix(graph, metapath).tocoo()
    return torch.from_numpy(np.vstack([coo.col, coo.row]).astype(np.int64))


def metapaths_for(ctx: BaselineContext, root: str) -> list:
    mps = ctx.metapaths.get(root)
    if not mps:
        raise ValueError(f'no metapaths configured for node type {root!r}')
    return list(mps)


def symmetric_metapaths(ctx: BaselineContext, root: str) -> list:
    out = []
    for mp in metapaths_for(ctx, root):
        steps = parse_metapath(mp)
        if steps[0][0] == root and steps[-1][-1] == root:
            out.append(mp)
    if not out:
        raise ValueError(f'no metapath starts and ends at {root!r}')
    return out


def metapath_names(metapaths: Sequence) -> List[str]:
    return [metapath_name(mp) for mp in metapaths]


def scipy_to_torch(mat: sp.spmatrix) -> Tensor:
    coo = mat.tocoo()
    index = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    return sparse_tensor(index, torch.from_numpy(coo.data.astype(np.float32)), coo.shape)


def row_normalize(mat: sp.spmatrix) -> sp.csr_matrix:
    mat = mat.tocsr().astype(np.float32)
    deg = np.asarray(mat.sum(1)).ravel()
    deg[deg == 0] = 1.0
    return (sp.diags(1.0 / deg) @ mat).tocsr()


class BilinearDecoder(nn.Module):
    def __init__(self, channels: int, gain: float = 1.414) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, channels))
        nn.init.xavier_normal_(self.weight, gain=gain)

    def forward(self, z_src: Tensor, z_dst: Tensor) -> Tensor:
        return ((z_src @ self.weight) * z_dst).sum(-1)


def l2_normalize(x: Tensor, eps: float = 1e-12) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=eps)
