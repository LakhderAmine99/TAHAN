"""HeCo (Wang et al., KDD 2021), schema/metapath view masking."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hgnn.models.common import BaselineModel, TypeInput, select
from hgnn.models.contrastive import CrossViewLoss, MetapathViews, SemanticAttention
from hgnn.transforms.metapath import relation_matrix

TASKS = ('node_classification',)


class HeCo(BaselineModel):
    self_supervised = True

    def __init__(self, ctx):
        super().__init__(ctx)
        p = ctx.params
        d = p['hidden']
        self.input = TypeInput(ctx, d)
        self.dropout = nn.Dropout(p['feature_dropout'])
        self.attn_dropout = nn.Dropout(p['attention_dropout'])
        self.views = MetapathViews(ctx, positive_count=p['positives'])
        self.mp_convs = nn.ModuleList(nn.Linear(d, d) for _ in range(self.views.num_paths))
        self.mp_activations = nn.ModuleList(nn.PReLU() for _ in self.mp_convs)
        self.mp_fusion = SemanticAttention(d, p['attention_dropout'])
        self.schema_fusion = SemanticAttention(d, p['attention_dropout'])
        self.contrast = CrossViewLoss(d, p['temperature'], p['schema_weight'], p['chunk_size'])
        self.rng = np.random.default_rng(ctx.seed)
        neighbors = sorted({t for s, _, t in ctx.edge_types if s == self.target_type})
        self.samples = dict(p['schema_samples']) or dict.fromkeys(neighbors, p['neighbors'])
        self.neighbors = {}
        self.attention = nn.ParameterDict()
        for t, count in self.samples.items():
            if t not in neighbors or count < 1:
                raise ValueError(f'invalid schema neighbor type or count: {t}, {count}')
            self.neighbors[t] = relation_matrix(ctx.graph, (self.target_type, t))
            self.attention[t] = nn.Parameter(torch.empty(2 * d))
            nn.init.normal_(self.attention[t], std=d ** -0.5)

    def _paths(self, x):
        views = [act(conv(torch.sparse.mm(self.views.adj(i), x)))
                 for i, (conv, act) in enumerate(zip(self.mp_convs, self.mp_activations))]
        return self.mp_fusion(views)

    def _schema(self, features):
        center = features[self.target_type]
        outputs = []
        for t, mat in self.neighbors.items():
            size = self.samples[t]
            ids = np.zeros((mat.shape[0], size), dtype=np.int64)
            nonempty = np.diff(mat.indptr) > 0
            for row in np.flatnonzero(nonempty):
                neighbors = mat.indices[mat.indptr[row]:mat.indptr[row + 1]]
                ids[row] = self.rng.choice(neighbors, size, replace=len(neighbors) < size)
            query, key = self.attn_dropout(self.attention[t]).chunk(2)
            values = features[t][torch.as_tensor(ids, device=center.device)]
            scores = F.leaky_relu((center @ query)[:, None] + values @ key)
            aggregated = (scores.softmax(1).unsqueeze(-1) * values).sum(1)
            valid = torch.as_tensor(nonempty, device=center.device)
            outputs.append(F.elu(aggregated) * valid[:, None])
        return self.schema_fusion(outputs)

    def ssl_loss(self, batch=None):
        features = {t: F.elu(self.dropout(x)) for t, x in self.input().items()}
        return self.contrast(self._schema(features), self._paths(features[self.target_type]),
                             self.views)

    def embed(self, index=None):
        x = F.elu(self.input.forward_type(self.target_type))
        return select(self._paths(x), index)


def build(ctx):
    return HeCo(ctx)
