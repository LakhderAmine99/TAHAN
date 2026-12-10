from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATConv

from hgnn.models.common import BaselineContext, BaselineModel, TypeInput, collapse, select

TASKS = ('node_classification', 'link_prediction')


class GAT(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden, heads, layers = p['hidden'], p['heads'], p['layers']
        self.graph = collapse(ctx.graph, self_loops=True)
        self.register_buffer('edge_index', self.graph.edge_index, persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.feat_drop = nn.Dropout(p['dropout'])
        kw = dict(negative_slope=p['slope'], dropout=p['dropout'], add_self_loops=False)
        self.convs = nn.ModuleList([GATConv(hidden, hidden, heads, **kw)])
        for _ in range(layers - 1):
            self.convs.append(GATConv(hidden * heads, hidden, heads, **kw))
        self.out = GATConv(hidden * heads, ctx.num_classes, 1, concat=False, **kw)

    def _forward(self):
        x = self.input()
        h = torch.cat([x[t] for t in self.graph.order])
        for conv in self.convs:
            h = F.elu(conv(self.feat_drop(h), self.edge_index))
        return self.out(self.feat_drop(h), self.edge_index), h

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        out, _ = self._forward()
        return select(self.graph.slice(out, self.target_type), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        _, hidden = self._forward()
        return select(self.graph.slice(hidden, self.target_type), index)


class GATLink(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden, heads, layers = p['hidden'], p['heads'], p['layers']
        self.graph = collapse(ctx.graph, self_loops=False)
        self.register_buffer('edge_index', self.graph.edge_index, persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.dropout = nn.Dropout(p['dropout'])
        self.convs = nn.ModuleList([GATConv(hidden, hidden, heads)])
        for _ in range(layers - 2):
            self.convs.append(GATConv(hidden * heads, hidden, heads))
        self.convs.append(GATConv(hidden * heads, hidden, 1))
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
    return GAT(ctx) if ctx.node_classification else GATLink(ctx)
