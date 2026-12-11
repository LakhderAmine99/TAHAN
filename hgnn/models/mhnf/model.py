"""MHNF (Sun et al.), hybrid metapath extraction and two-level attention."""
import torch
from torch import nn
from torch_geometric.utils import softmax

from hgnn.models.common import BaselineModel, TypeInput, collapse, select

TASKS = ('node_classification',)


class MHNF(BaselineModel):
    def __init__(self, ctx):
        super().__init__(ctx)
        p, hidden = ctx.params, ctx.params['hidden']
        self.graph = collapse(ctx.graph, self_loops=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        indices, kinds = [], []
        for i, (s, r, t) in enumerate(ctx.edge_types):
            src, dst = ctx.graph[s, r, t].edge_index
            indices.append(torch.stack((dst + self.graph.offsets[t], src + self.graph.offsets[s])))
            kinds.append(torch.full((src.numel(),), i, dtype=torch.long))
        row, col = torch.cat(indices, 1)
        n = self.graph.num_nodes
        pairs, inverse = (row * n + col).unique(return_inverse=True)
        self.register_buffer('row', pairs // n, persistent=False)
        self.register_buffer('col', pairs % n, persistent=False)
        self.register_buffer('pair_index', inverse, persistent=False)
        self.register_buffer('kinds', torch.cat(kinds), persistent=False)
        self.weights = nn.Parameter(torch.empty(p['channels'], p['hops'], len(kinds)))
        nn.init.normal_(self.weights, std=0.01)
        self.projections = nn.ModuleList(nn.Linear(hidden, hidden) for _ in self.weights)
        self.hop_scores = nn.ModuleList(self._score(hidden) for _ in self.weights)
        self.path_score = self._score(hidden)
        self.classifier = nn.Linear(hidden, ctx.num_classes)

    @staticmethod
    def _score(d):
        return nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False))

    def _transition(self, weight):
        # A node pair can have several relation types. Sum their logits before
        # the row softmax in Eq. (2).
        logits = weight.new_zeros(self.row.numel()).index_add_(0, self.pair_index, weight[self.kinds])
        return softmax(logits, self.row, num_nodes=self.graph.num_nodes)

    def embed(self, index=None):
        x = torch.cat(list(self.input().values()))
        paths = []
        for weights, project, score in zip(self.weights, self.projections, self.hop_scores):
            hops, factors = [], []
            # Apply each prefix product to features without forming dense
            # multi-hop adjacency matrices. The last column tracks row sums.
            base = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
            for weight in weights:
                factors.append(self._transition(weight))
                h = base
                for values in reversed(factors):
                    h = torch.zeros_like(h).index_add_(0, self.row, values[:, None] * h[self.col])
                pooled = (x + h[:, :-1]) / (1 + h[:, -1:])
                target = select(self.graph.slice(pooled, self.target_type), index)
                hops.append(project(target).relu())
            stacked = torch.stack(hops, 1)
            paths.append((score(stacked).softmax(1) * stacked).sum(1))
        stacked = torch.stack(paths, 1)
        return (self.path_score(stacked).softmax(1) * stacked).sum(1)

    def logits(self, index=None):
        return self.classifier(self.embed(index))


def build(ctx):
    return MHNF(ctx)
