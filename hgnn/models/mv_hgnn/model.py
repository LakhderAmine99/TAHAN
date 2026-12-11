"""MV-HGNN (Zeng et al., Data Science and Engineering 2024)."""
from itertools import combinations

import torch
from torch import nn
import torch.nn.functional as F

from hgnn.models.common import BaselineModel, TypeInput, collapse, row_normalize, scipy_to_torch, select
from hgnn.models.mv_hgnn.views import auxiliary_views
from hgnn.transforms.metapath import relation_matrix

TASKS = ('node_classification',)


def _mlp(in_channels, hidden, dropout):
    return nn.Sequential(nn.Linear(in_channels, hidden), nn.LayerNorm(hidden),
                         nn.PReLU(), nn.Dropout(dropout))


class ViewEncoder(nn.Module):
    def __init__(self, channels, hidden, heads, dropout):
        super().__init__()
        self.project = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(channels))
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.readout = _mlp(channels * hidden, hidden, dropout)

    def forward(self, messages):
        tokens = torch.stack([layer(x) for layer, x in zip(self.project, messages)], 1)
        attention, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.readout((tokens + attention).flatten(1))


class MVHGNN(BaselineModel):
    def __init__(self, ctx):
        super().__init__(ctx)
        p, d = ctx.params, ctx.params['hidden']
        flat = collapse(ctx.graph, self_loops=False)
        self.input = TypeInput(ctx, d)
        self.types = flat.order
        self.relations = {}
        for s, _, t in ctx.edge_types:
            if (s, t) not in self.relations:
                name = f'relation_{len(self.relations)}'
                adj = row_normalize(relation_matrix(ctx.graph, (s, t)))
                self.register_buffer(name, scipy_to_torch(adj), persistent=False)
                self.relations[s, t] = name
        # The paper counts node types in the path length (a direct path has length 2).
        frontier = [(ctx.target_type,)]
        self.paths = list(frontier)
        for _ in range(1, p['path_length']):
            frontier = [path + (dst,) for path in frontier for src, dst in self.relations
                        if path[-1] == src]
            self.paths.extend(frontier)
        for view, matrices in zip(('feature', 'ppr'), auxiliary_views(ctx, flat)):
            for i, t in enumerate(self.types):
                self.register_buffer(f'{view}_{i}', scipy_to_torch(matrices[t]), persistent=False)
        self.encoders = nn.ModuleList(ViewEncoder(count, d, p['heads'], p['dropout'])
                                      for count in (len(self.paths), len(self.types), len(self.types)))
        self.fuse = _mlp(3 * d, d, p['dropout'])
        self.classifier = nn.Sequential(nn.Linear(d, ctx.num_classes), nn.PReLU())
        self.balance = p['agreement']

    def _views(self, index):
        x = self.input()
        original = []
        for path in self.paths:
            h = x[path[-1]]
            for step in reversed(list(zip(path, path[1:]))):
                h = torch.sparse.mm(getattr(self, self.relations[step]), h)
            original.append(select(h, index))
        out = [self.encoders[0](original)]
        for view, encoder in zip(('feature', 'ppr'), self.encoders[1:]):
            messages = [select(torch.sparse.mm(getattr(self, f'{view}_{i}'), x[t]), index)
                        for i, t in enumerate(self.types)]
            out.append(encoder(messages))
        return out

    def embed(self, index=None):
        return self.fuse(torch.cat(self._views(index), -1))

    def logits(self, index=None):
        return self.classifier(self.embed(index))

    def classification_loss(self, index, labels):
        views = self._views(index)
        logits = self.classifier(self.fuse(torch.cat(views, -1)))
        distance = torch.stack([(a - b).norm(dim=-1).mean() for a, b in combinations(views, 2)]).mean()
        return F.cross_entropy(logits, labels) + self.balance * distance


def build(ctx):
    return MVHGNN(ctx)
