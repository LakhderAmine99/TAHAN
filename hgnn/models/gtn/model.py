from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hgnn.models.common import BaselineContext, BaselineModel, collapse, select

TASKS = ('node_classification',)


def _sparse(index: Tensor, values: Tensor, n: int) -> Tensor:
    return torch.sparse_coo_tensor(index, values, (n, n)).coalesce()


def gtn_norm(h: Tensor, add: bool) -> Tensor:
    n = h.size(0)
    index, values = h.indices(), h.values()
    off = index[0] != index[1]
    index, values = index[:, off], values[off]
    if add:
        loops = torch.arange(n, device=values.device)
        index = torch.cat([index, torch.stack([loops, loops])], 1)
        values = torch.cat([values, torch.ones(n, device=values.device, dtype=values.dtype)])
    col_sum = torch.zeros(n, device=values.device, dtype=values.dtype).index_add_(
        0, index[1], values)
    inv = col_sum.pow(-1)
    inv[torch.isinf(inv)] = 0
    return _sparse(index, values * inv[index[1]], n)


class GTConv(nn.Module):
    def __init__(self, num_edge: int, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((channels, num_edge), 0.1))

    def forward(self, index: Tensor, edge_kind: Tensor, n: int) -> List[Tensor]:
        filt = F.softmax(self.weight, dim=1)
        return [_sparse(index, filt[c][edge_kind], n) for c in range(filt.size(0))]


class GTLayer(nn.Module):
    def __init__(self, num_edge: int, channels: int, first: bool) -> None:
        super().__init__()
        self.first = first
        self.conv1 = GTConv(num_edge, channels)
        self.conv2 = GTConv(num_edge, channels) if first else None

    def forward(self, index, edge_kind, n, h_prev: Optional[List[Tensor]] = None):
        a = self.conv1(index, edge_kind, n)
        if self.first:
            b = self.conv2(index, edge_kind, n)
            return [torch.sparse.mm(x, y).coalesce() for x, y in zip(a, b)]
        return [torch.sparse.mm(x, y).coalesce() for x, y in zip(h_prev, a)]


class GTN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        self.p = p
        self.graph = collapse(ctx.graph, self_loops=False)
        n = self.graph.num_nodes
        rel_index, rel_kind = [], []
        for k, (s, r, d) in enumerate(self.graph.relations):
            ei = ctx.graph[(s, r, d)].edge_index.long()
            rel_index.append(torch.stack([ei[0] + self.graph.offsets[s],
                                          ei[1] + self.graph.offsets[d]]))
            rel_kind.append(torch.full((ei.size(1),), k, dtype=torch.long))
        loops = torch.arange(n)
        rel_index.append(torch.stack([loops, loops]))
        rel_kind.append(torch.full((n,), len(self.graph.relations), dtype=torch.long))
        self.register_buffer('rel_index', torch.cat(rel_index, 1), persistent=False)
        self.register_buffer('rel_kind', torch.cat(rel_kind), persistent=False)
        num_edge = len(self.graph.relations) + 1
        channels, w_out = p['num_channels'], p['node_dim']
        self.layers = nn.ModuleList([GTLayer(num_edge, channels, i == 0)
                                     for i in range(p['num_layers'])])
        self.weights = nn.ParameterDict()
        for t in self.graph.order:
            x = ctx.features.get(t)
            if x is not None:
                self.register_buffer(f'x_{t}', x.float(), persistent=False)
            w = nn.Parameter(torch.empty(ctx.in_dim(t), w_out))
            nn.init.xavier_uniform_(w)
            self.weights[t] = w
        self.linear1 = nn.Linear(w_out * channels, w_out)
        self.linear2 = nn.Linear(w_out, ctx.num_classes)

    def _projected(self) -> Tensor:
        out = []
        for t in self.graph.order:
            x = getattr(self, f'x_{t}', None)
            out.append(self.weights[t] if x is None else x @ self.weights[t])
        return torch.cat(out, 0)

    def _hidden(self) -> Tensor:
        n = self.graph.num_nodes
        h = None
        for i, layer in enumerate(self.layers):
            if i and self.p['norm']:
                h = [gtn_norm(x, add=False) for x in h]
            h = layer(self.rel_index, self.rel_kind, n, h)
        xw = self._projected()
        outs = []
        for hc in h:
            hn = gtn_norm(hc, add=True)
            hn_t = torch.sparse_coo_tensor(hn.indices().flip(0), hn.values(), (n, n))
            outs.append(F.relu(torch.sparse.mm(hn_t, xw)))
        x = F.relu(self.linear1(torch.cat(outs, 1)))
        return self.graph.slice(x, self.target_type)

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self.linear2(self._hidden()), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self._hidden(), index)

    def parameter_groups(self, train_cfg: dict) -> List[dict]:
        wd = train_cfg['weight_decay']
        rest = [p for n, p in self.named_parameters() if not n.startswith('layers.')]
        groups = [{'params': rest, 'lr': train_cfg['lr'], 'weight_decay': wd}]
        if self.p['adaptive_lr']:
            groups.append({'params': list(self.layers.parameters()),
                           'lr': self.p['gt_lr'], 'weight_decay': wd})
        else:
            groups[0]['params'] = list(self.parameters())
        return groups

    def on_epoch_start(self, epoch: int, optimizer=None) -> None:
        if optimizer is None:
            return
        for group in optimizer.param_groups:
            if group['lr'] > self.p['gt_lr_floor']:
                group['lr'] = group['lr'] * self.p['gt_lr_decay']


def build(ctx: BaselineContext) -> BaselineModel:
    return GTN(ctx)
