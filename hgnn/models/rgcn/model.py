from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import RGCNConv

from hgnn.models.common import BaselineContext, BaselineModel, TypeInput, collapse, select

TASKS = ('node_classification', 'link_prediction')


class RelDistMult(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rel = nn.Parameter(torch.empty(1, channels))
        nn.init.xavier_uniform_(self.rel, gain=nn.init.calculate_gain('relu'))

    def forward(self, z_src: Tensor, z_dst: Tensor) -> Tensor:
        return (z_src * self.rel * z_dst).sum(-1)


class RGCN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        self.p = p
        hidden = p['hidden']
        self.graph = collapse(ctx.graph, self_loops=False)
        self.register_buffer('edge_index', self.graph.edge_index, persistent=False)
        self.register_buffer('edge_type', self.graph.edge_type, persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        rels = len(self.graph.relations)
        kw = dict(num_bases=p['num_bases'], num_blocks=p['num_blocks'],
                  root_weight=p['self_loop'], aggr='mean')
        self.link = not ctx.node_classification
        n_hidden = p['layers'] if self.link else p['layers'] - 2
        self.convs = nn.ModuleList([RGCNConv(hidden, hidden, rels, **kw)
                                    for _ in range(n_hidden)])
        if not self.link:
            self.convs.append(RGCNConv(hidden, ctx.num_classes, rels,
                                       num_bases=p['num_bases'],
                                       root_weight=p['self_loop'], aggr='mean'))
        self.dropout = nn.Dropout(p['dropout'])
        self.rel_emb: Optional[RelDistMult] = None

    def _forward(self):
        x = self.input()
        h = torch.cat([x[t] for t in self.graph.order])
        hidden = h
        last = len(self.convs) - 1
        for i, conv in enumerate(self.convs):
            h = conv(h, self.edge_index, self.edge_type)
            if self.link:
                h = self.dropout(F.relu(h) if i < last else h)
            elif i < last:
                h = self.dropout(F.relu(h))
                hidden = h
        return h, hidden

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        out, _ = self._forward()
        return select(self.graph.slice(out, self.target_type), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        _, hidden = self._forward()
        return select(self.graph.slice(hidden, self.target_type), index)

    def node_embeddings(self) -> Dict[str, Tensor]:
        out, _ = self._forward()
        self._last_embedding = out
        return self.graph.split(out)

    def build_decoder(self, name: str, channels: int) -> Optional[nn.Module]:
        self.rel_emb = RelDistMult(channels)
        return self.rel_emb

    def link_loss(self, src, dst, neg, score) -> Optional[Tensor]:
        pos, negs = score(src, dst), score(src, neg)
        logits = torch.cat([pos, negs])
        labels = torch.cat([torch.ones_like(pos), torch.zeros_like(negs)])
        if self.p['sigmoid_before_bce']:
            logits = torch.sigmoid(logits)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        reg = self._last_embedding.pow(2).mean() + self.rel_emb.rel.pow(2).mean()
        return loss + self.p['regularization'] * reg


def build(ctx: BaselineContext) -> BaselineModel:
    return RGCN(ctx)
