from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GCNConv

from hgnn.models.common import (BaselineContext, BaselineModel, TypeInput, collapse,
                              gcn_norm_adjacency, select)

TASKS = ('node_classification', 'link_prediction')


class SparseGraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, weight: bool = True) -> None:
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False) if weight else None
        self.bias = nn.Parameter(torch.zeros(out_channels))
        if self.lin is not None:
            nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, adj: Tensor, x: Tensor) -> Tensor:
        if self.lin is not None:
            x = self.lin(x)
        return torch.sparse.mm(adj, x) + self.bias


class GCN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden, layers = p['hidden'], p['layers']
        self.graph = collapse(ctx.graph, self_loops=True)
        self.register_buffer('adj', gcn_norm_adjacency(self.graph.edge_index,
                                                       self.graph.num_nodes),
                             persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.dropout = nn.Dropout(p['dropout'])
        self.convs = nn.ModuleList([SparseGraphConv(hidden, hidden, weight=False)])
        for _ in range(layers - 1):
            self.convs.append(SparseGraphConv(hidden, hidden))
        out = ctx.num_classes if ctx.node_classification else hidden
        self.convs.append(SparseGraphConv(hidden, out))

    def _forward(self):
        x = self.input()
        h = torch.cat([x[t] for t in self.graph.order])
        for conv in self.convs[:-1]:
            h = F.elu(conv(self.adj, self.dropout(h)))
        hidden = h
        return self.convs[-1](self.adj, self.dropout(h)), hidden

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        out, _ = self._forward()
        return select(self.graph.slice(out, self.target_type), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        _, hidden = self._forward()
        return select(self.graph.slice(hidden, self.target_type), index)


class GCNLink(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden = p['hidden']
        self.graph = collapse(ctx.graph, self_loops=False)
        self.register_buffer('edge_index', self.graph.edge_index, persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.dropout = nn.Dropout(p['dropout'])
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(p['layers'])])
        for conv in self.convs:
            nn.init.xavier_normal_(conv.lin.weight, gain=1.4)

    def node_embeddings(self) -> Dict[str, Tensor]:
        x = self.input()
        h = torch.cat([x[t] for t in self.graph.order])
        for i, conv in enumerate(self.convs):
            if i:
                h = self.dropout(h)
            h = conv(h, self.edge_index)
            if i < len(self.convs) - 1:
                h = F.elu(h)
        return self.graph.split(h)


def build(ctx: BaselineContext) -> BaselineModel:
    return GCN(ctx) if ctx.node_classification else GCNLink(ctx)
