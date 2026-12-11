"""GTC (Sun et al.), relation GNN and metapath-aware Hop2Token."""
import torch
from torch import nn
import torch.nn.functional as F

from hgnn.models.common import BaselineModel, TypeInput, select
from hgnn.models.contrastive import CrossViewLoss, MetapathViews

TASKS = ('node_classification',)


class HopAttentionBlock(nn.Module):
    def __init__(self, d, heads, dropout, attention_dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = max(1, d // heads)
        inner = heads * self.head_dim
        self.qkv = nn.Linear(d, 3 * inner)
        self.out = nn.Linear(inner, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = attention_dropout

    def forward(self, tokens):
        batch, length, _ = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        message = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attention_dropout if self.training else 0.0)
        tokens = tokens + self.dropout(self.out(message.transpose(1, 2).reshape(batch, length, -1)))
        return tokens + self.dropout(self.ffn(self.norm2(tokens)))


class HopEncoder(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.project = nn.Linear(d, d)
        self.blocks = nn.Sequential(*[HopAttentionBlock(d, p['heads'], p['dropout'],
                                      p['attention_dropout']) for _ in range(p['layers'])])
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Linear(2 * d, 1)
        self.hops = p['hops']
        if self.hops < 1:
            raise ValueError('Hop2Token needs at least one hop')

    def forward(self, x, adj):
        hops = [self.project(x)]
        for _ in range(self.hops):
            hops.append(torch.sparse.mm(adj, hops[-1]))
        tokens = self.norm(self.blocks(torch.stack(hops, dim=1)))
        center, others = tokens[:, :1], tokens[:, 1:]
        score = self.readout(torch.cat((center.expand_as(others), others), dim=-1))
        return center[:, 0] + (score.softmax(1) * others).sum(1)


class GTC(BaselineModel):
    self_supervised = True

    def __init__(self, ctx):
        super().__init__(ctx)
        p, d = ctx.params, ctx.params['hidden']
        self.input = TypeInput(ctx, d)
        self.drop = nn.Dropout(p['feature_dropout'])
        self.views = MetapathViews(ctx, min_paths=p['positive_threshold'])
        self.paths = nn.ModuleList(HopEncoder(d, p) for _ in range(self.views.num_paths))
        self.semantic_scores = nn.ModuleList(
            nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Dropout(p['attention_dropout']),
                          nn.Linear(d, 1, bias=False), nn.ELU()) for _ in self.paths)
        self.contrast = CrossViewLoss(d, p['temperature'], p['schema_weight'], p['chunk_size'])
        self.relations = ctx.edge_types
        for i, et in enumerate(self.relations):
            src, dst = ctx.graph[et].edge_index
            degree = dst.bincount(minlength=ctx.num_nodes[et[-1]]).clamp_min(1).float()
            adj = torch.sparse_coo_tensor(torch.stack((dst, src)), 1 / degree[dst],
                                          (ctx.num_nodes[et[-1]], ctx.num_nodes[et[0]]))
            self.register_buffer(f'relation_{i}', adj.coalesce().to_sparse_csr(), persistent=False)
        dims = [d] + [2 * d] * (p['gnn_layers'] - 1) + [d]
        self.layers = nn.ModuleList(nn.ModuleList(nn.Linear(a, b) for _ in self.relations)
                                    for a, b in zip(dims, dims[1:]))

    def _gnn(self, features):
        h = {t: F.elu(self.drop(x)) for t, x in features.items()}
        for layer in self.layers:
            out = {t: x.new_zeros((len(x), layer[0].out_features)) for t, x in h.items()}
            for i, (s, _, t) in enumerate(self.relations):
                out[t] = out[t] + layer[i](torch.sparse.mm(getattr(self, f'relation_{i}'), h[s]))
            h = {t: x.relu() for t, x in out.items()}
        return h[self.target_type]

    def _hops(self, x):
        encoded = [encoder(x, self.views.adj(i)) for i, encoder in enumerate(self.paths)]
        scores = torch.stack([score(z) for score, z in zip(self.semantic_scores, encoded)], dim=1)
        return (scores.softmax(1) * torch.stack(encoded, dim=1)).sum(1)

    def ssl_loss(self, batch=None):
        features = self.input()
        return self.contrast(self._gnn(features), self._hops(features[self.target_type]), self.views)

    def embed(self, index=None):
        return select(self._hops(self.input.forward_type(self.target_type)), index)


def build(ctx):
    return GTC(ctx)
