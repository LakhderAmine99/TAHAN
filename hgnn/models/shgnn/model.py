from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import scatter

from hgnn.models.common import (BaselineContext, BaselineModel, collapse, select,
                              symmetric_metapaths)
from hgnn.models.magnn.instances import path_position_counts
from hgnn.transforms.metapath import parse_metapath, relation_matrix

TASKS = ('node_classification',)


def _as_tensor(x) -> Tensor:
    if sp.issparse(x):
        coo = x.tocoo()
        index = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        return torch.sparse_coo_tensor(index, torch.from_numpy(coo.data.astype(np.float32)),
                                       coo.shape).coalesce()
    return torch.from_numpy(np.asarray(x, dtype=np.float32))


def propagated_features(ctx: BaselineContext) -> Dict[str, Tensor]:
    target = ctx.target_type
    x = ctx.features.get(target)
    base = (x.numpy().astype(np.float32) if x is not None
            else sp.identity(ctx.num_nodes[target], dtype=np.float32, format='csr'))
    feats = {target: base}
    frontier = [target]
    neighbours = {}
    for s, _, d in ctx.edge_types:
        neighbours.setdefault(s, []).append(d)
    while frontier:
        nxt = []
        for parent in frontier:
            for child in neighbours.get(parent, []):
                if child in feats:
                    continue
                adj = relation_matrix(ctx.graph, (parent, child)).astype(np.float32).tocsc()
                col = np.asarray(adj.sum(0)).ravel()
                col[col == 0] = 1.0
                norm = adj @ sp.diags(1.0 / col)
                feats[child] = (norm.T @ feats[parent]).astype(np.float32)
                nxt.append(child)
        frontier = nxt
    return {t: _as_tensor(v) for t, v in feats.items()}


def degree_index(values: np.ndarray):
    levels, index = np.unique(values, return_inverse=True)
    return torch.from_numpy(index.astype(np.int64)), len(levels)


def cos_attention(child: Tensor, parent: Tensor, src: Tensor, dst: Tensor,
                  n_parent: int) -> Tensor:
    cos = F.cosine_similarity(child[src], parent[dst], dim=-1, eps=0.0)
    cos = torch.nan_to_num(cos, nan=0.0)
    w = torch.exp(cos)
    total = scatter(w, dst, dim=0, dim_size=n_parent, reduce='sum')
    return w / total[dst]


class MetapathSpecific(nn.Module):
    def __init__(self, steps: List[tuple]) -> None:
        super().__init__()
        self.steps = steps

    def forward(self, features: Dict[str, Tensor], edges: List[Tensor], target: str) -> Tensor:
        hidden = features[target]
        for (child, parent), ei in zip(self.steps, edges):
            src, dst = ei
            n_parent = features[parent].size(0)
            alpha = cos_attention(features[child], features[parent], src, dst, n_parent)
            hidden = scatter(hidden[src] * alpha.unsqueeze(-1), dst, dim=0,
                             dim_size=n_parent, reduce='sum')
        return hidden


class CenterTypeSpecific(nn.Module):
    def __init__(self, metapaths: List[List[tuple]], dim: int) -> None:
        super().__init__()
        self.metapath_layers = nn.ModuleList([MetapathSpecific(m) for m in metapaths])
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, 1, bias=False)
        nn.init.xavier_normal_(self.fc1.weight, gain=1.414)
        nn.init.xavier_normal_(self.fc2.weight, gain=1.414)

    def forward(self, features, edges_per_metapath, target) -> Tensor:
        outs = [F.elu(layer(features, edges, target))
                for layer, edges in zip(self.metapath_layers, edges_per_metapath)]
        beta = torch.cat([self.fc2(torch.tanh(self.fc1(o)).mean(0)) for o in outs])
        beta = F.softmax(beta, dim=0).view(-1, 1, 1)
        return (beta * torch.stack(outs)).sum(0)


class SHGNNLayer(nn.Module):
    def __init__(self, metapaths, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.ctr = CenterTypeSpecific(metapaths, in_dim)
        self.fc = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)

    def forward(self, features: Dict[str, Tensor], edges, target: str):
        h = {t: torch.zeros_like(x) for t, x in features.items()}
        h[target] = self.ctr(features, edges, target)
        return {t: self.fc(x) for t, x in h.items()}, h


class SHGNN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        tgt = ctx.target_type
        hidden = p['hidden']
        graph = collapse(ctx.graph, self_loops=False)
        self.order = graph.order
        mps = symmetric_metapaths(ctx, tgt)
        self.metapath_steps = [parse_metapath(mp) for mp in mps]
        self.edge_keys = []
        for m, steps in enumerate(self.metapath_steps):
            for k, step in enumerate(steps):
                coo = relation_matrix(ctx.graph, step).tocoo()
                ei = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
                self.register_buffer(f'edge_{m}_{k}', ei, persistent=False)
        feats = propagated_features(ctx) if p['propagate_target_features'] else {}
        for t in self.order:
            x = feats.get(t, ctx.features.get(t))
            if x is None:
                raise ValueError(f'SHGNN needs input features for node type {t!r}; '
                                 f'set propagate_target_features or provide features')
            self.register_buffer(f'x_{t}', x if x.is_sparse else x.float(), persistent=False)
        count = path_position_counts(ctx.graph, mps, graph.offsets, graph.num_nodes)
        adj = sp.csr_matrix((np.ones(graph.edge_index.size(1)),
                             (graph.edge_index[0].numpy(), graph.edge_index[1].numpy())),
                            shape=(graph.num_nodes, graph.num_nodes))
        adj.data[:] = 1.0
        count2 = adj.T @ count
        idx1, n1 = degree_index(count)
        idx2, n2 = degree_index(count2)
        self.register_buffer('deg1', idx1, persistent=False)
        self.register_buffer('deg2', idx2, persistent=False)
        self.n1 = n1
        self.offsets, self.sizes = graph.offsets, graph.sizes
        self.fc = nn.ModuleDict()
        self.fc_c = nn.ModuleDict()
        for t in self.order:
            fc = nn.Linear(getattr(self, f'x_{t}').size(1), hidden, bias=True)
            fc_c = nn.Linear(n1 + n2, hidden, bias=True)
            nn.init.xavier_normal_(fc.weight, gain=1.414)
            nn.init.xavier_normal_(fc_c.weight, gain=1.414)
            self.fc[t], self.fc_c[t] = fc, fc_c
        self.slope = p['negative_slope']
        self.feat_drop = nn.Dropout(p['dropout']) if p['dropout'] > 0 else nn.Identity()
        dim = hidden * 2
        layers = [SHGNNLayer(self.metapath_steps, dim, dim) for _ in range(p['layers'] - 1)]
        layers.append(SHGNNLayer(self.metapath_steps, dim, ctx.num_classes))
        self.layers = nn.ModuleList(layers)

    def _edges(self) -> List[List[Tensor]]:
        return [[getattr(self, f'edge_{m}_{k}') for k in range(len(steps))]
                for m, steps in enumerate(self.metapath_steps)]

    def _degree_input(self, t: str) -> Tensor:
        start, n = self.offsets[t], self.sizes[t]
        w = self.fc_c[t].weight
        d1 = self.deg1[start:start + n]
        d2 = self.deg2[start:start + n]
        return w[:, d1].t() + w[:, self.n1 + d2].t() + self.fc_c[t].bias

    def _forward(self):
        feats = {}
        for t in self.order:
            x = getattr(self, f'x_{t}')
            lin = self.fc[t]
            a = (torch.sparse.mm(x, lin.weight.t()) + lin.bias) if x.is_sparse else lin(x)
            a = F.leaky_relu(a, self.slope)
            b = F.leaky_relu(self._degree_input(t), self.slope)
            feats[t] = self.feat_drop(torch.cat([a, b], 1))
        edges = self._edges()
        h = feats
        for layer in self.layers[:-1]:
            out, _ = layer(h, edges, self.target_type)
            h = {t: F.elu(x) for t, x in out.items()}
        out, h = self.layers[-1](h, edges, self.target_type)
        return out[self.target_type], h[self.target_type]

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self._forward()[0], index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self._forward()[1], index)


def build(ctx: BaselineContext) -> BaselineModel:
    return SHGNN(ctx)
