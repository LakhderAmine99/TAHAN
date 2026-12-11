"""GATNE (Cen et al., KDD 2019), relation-conditioned multiplex embeddings."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hgnn.models.common import BaselineModel, TypeInput, collapse
from hgnn.models.walks import typed_negatives, walk_graph, walk_pairs

TASKS = ('link_prediction',)


class GATNE(BaselineModel):
    self_supervised = True
    partial_embeddings = True

    def __init__(self, ctx):
        super().__init__(ctx)
        p = self.params = ctx.params
        self.flat = collapse(ctx.graph, self_loops=False)
        relations = [et for et in ctx.edge_types if not (
            et[1].startswith('rev_') and (et[2], et[1][4:], et[0]) in ctx.edge_types)]
        self.target_relation = relations.index(p['target_edge_type'])
        self.rng = np.random.default_rng(ctx.seed)
        self.walk_graphs = [walk_graph(ctx.graph, self.flat, [et]) for et in relations]
        for i, adj in enumerate(self.walk_graphs):
            ids = np.arange(self.flat.num_nodes)
            samples = np.tile(ids[:, None], (1, p['neighbors']))
            for node in np.flatnonzero(np.diff(adj.indptr)):
                row = adj.indices[adj.indptr[node]:adj.indptr[node + 1]]
                samples[node] = self.rng.choice(row, p['neighbors'], replace=len(row) < p['neighbors'])
            self.register_buffer(f'neighbors_{i}', torch.from_numpy(samples).long(), persistent=False)
        bounds = np.cumsum([0] + [self.flat.sizes[t] for t in self.flat.order])
        self.register_buffer('boundaries', torch.from_numpy(bounds).long(), persistent=False)
        variant = p['variant'].lower()
        if variant not in ('auto', 't', 'i'):
            raise ValueError('GATNE variant must be auto, t or i')
        self.inductive = bool(ctx.features) if variant == 'auto' else variant == 'i'
        n, d, e, a = self.flat.num_nodes, p['hidden'], p['edge_dim'], p['attention_dim']
        self.base = TypeInput(ctx, d) if self.inductive else nn.Embedding(n, d)
        self.edges = nn.ModuleList(TypeInput(ctx, e) if self.inductive else nn.Embedding(n, e)
                                   for _ in relations)
        self.attributes = nn.ModuleList(TypeInput(ctx, d, bias=False) for _ in relations
                                        ) if self.inductive else None
        self.keys = nn.Parameter(torch.empty(len(relations), e, a))
        self.query = nn.Parameter(torch.empty(len(relations), a))
        self.transform = nn.Parameter(torch.empty(len(relations), e, d))
        self.context = nn.Embedding(n, d)
        for weight in (self.keys, self.query, self.transform, self.context.weight):
            nn.init.xavier_uniform_(weight)

    def _lookup(self, layer, ids):
        if not self.inductive:
            return layer(ids)
        flat_ids = ids.reshape(-1)
        types = torch.bucketize(flat_ids, self.boundaries[1:-1], right=True)
        out = self.keys.new_zeros(len(flat_ids), layer.out_channels)
        for i, t in enumerate(self.flat.order):
            rows = types == i
            if rows.any():
                out[rows] = layer.forward_type(t, flat_ids[rows] - self.flat.offsets[t])
        return out.reshape(*ids.shape, layer.out_channels)

    def _encode(self, ids, relation):
        base = self._lookup(self.base, ids)
        edge = torch.stack([self._lookup(layer, getattr(self, f'neighbors_{i}')[ids]).mean(1)
                            for i, layer in enumerate(self.edges)], dim=1)
        attention = (edge @ self.keys[relation]).tanh() @ self.query[relation]
        pooled = (attention.softmax(1)[:, :, None] * edge).sum(1)
        out = base + self.params['alpha'] * (pooled @ self.transform[relation])
        if self.inductive:
            out = out + self.params['beta'] * self._lookup(self.attributes[relation], ids)
        return F.normalize(out, dim=-1)

    def embed_nodes(self, node_type, index):
        return self._encode(index + self.flat.offsets[node_type], self.target_relation)

    def ssl_batches(self):
        for relation in self.rng.permutation(len(self.walk_graphs)):
            for src, pos in walk_pairs(self.walk_graphs[relation], self.params, self.rng):
                yield int(relation), src, pos

    def ssl_loss(self, batch=None):
        relation, src, pos = next(self.ssl_batches()) if batch is None else batch
        src, pos = [torch.as_tensor(x, device=self.keys.device) for x in (src, pos)]
        neg, valid = typed_negatives(pos, self.boundaries, self.params['negatives'])
        z = self._encode(src, relation)
        positive = (z * self.context(pos)).sum(-1)
        negative = (z[:, None] * self.context(neg)).sum(-1)
        return (F.softplus(-positive) + (F.softplus(negative) * valid).sum(1)).mean()


def build(ctx):
    return GATNE(ctx)
