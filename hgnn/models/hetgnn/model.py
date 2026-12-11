"""HetGNN (Zhang et al., KDD 2019) with the benchmark's node content."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hgnn.models.common import BaselineModel, TypeInput, collapse
from hgnn.models.walks import typed_negatives, walk_graph, walk_pairs, walk_step

TASKS = ('node_classification', 'link_prediction')


def frequent_neighbors(adj, flat, p, rng):
    limits = dict(p['type_limits'])
    sizes = {t: limits.get(t, p['neighbors']) for t in flat.order}
    if (min(sizes.values()) < 1 or p['rwr_visits'] < 1
            or not 0 <= p['restart'] < 1):
        raise ValueError('invalid HetGNN restart probability or neighborhood size')
    tables = {t: np.full((flat.num_nodes, k), -1, dtype=np.int64) for t, k in sizes.items()}
    for start in range(0, flat.num_nodes, 256):
        roots = np.arange(start, min(start + 256, flat.num_nodes))
        current = roots.copy()
        visits = []
        for _ in range(p['rwr_visits']):
            current = np.where(rng.random(len(roots)) < p['restart'], roots, current)
            current = walk_step(adj, current, rng)
            visits.append(current)
        for root, walked in zip(roots, np.stack(visits, 1)):
            nodes, counts = np.unique(walked[walked != root], return_counts=True)
            ranked = nodes[np.lexsort((nodes, -counts))]
            for t, table in tables.items():
                local = ranked - flat.offsets[t]
                keep = local[(local >= 0) & (local < flat.sizes[t])][:sizes[t]]
                if len(keep):
                    table[root] = np.resize(keep, sizes[t])
    return tables


class HetGNN(BaselineModel):
    self_supervised = True
    partial_embeddings = True

    def __init__(self, ctx):
        super().__init__(ctx)
        p = self.params = ctx.params
        d = p['hidden']
        if d < 2 or d % 2:
            raise ValueError('HetGNN hidden width must be positive and even')
        self.rng = np.random.default_rng(ctx.seed)
        self.flat = collapse(ctx.graph, self_loops=False)
        self.adj = walk_graph(ctx.graph, self.flat, ctx.edge_types)
        self.input = TypeInput(ctx, d, types=self.flat.order)
        self.content = nn.ModuleDict()
        self.aggregate = nn.ModuleDict()
        tables = frequent_neighbors(self.adj, self.flat, p, self.rng)
        for i, t in enumerate(self.flat.order):
            self.content[t] = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True)
            self.aggregate[t] = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True)
            self.register_buffer(f'neighbors_{i}', torch.from_numpy(tables[t]), persistent=False)
        ends = np.cumsum([0] + [self.flat.sizes[t] for t in self.flat.order])
        self.register_buffer('boundaries', torch.from_numpy(ends).long(), persistent=False)
        self.attention = nn.Embedding(len(self.flat.order), 2 * d)
        nn.init.xavier_uniform_(self.attention.weight)

    def _content(self, t, ids):
        unique, inv = ids.unique(return_inverse=True)
        # Each benchmark supplies at most one content vector per node.
        sequence = self.input.forward_type(t, unique).unsqueeze(1)
        encoded, _ = self.content[t](sequence)
        return encoded.mean(1)[inv]

    def _embed_global(self, ids):
        types = torch.bucketize(ids, self.boundaries[1:-1], right=True)
        center = self.attention.weight.new_zeros(len(ids), self.params['hidden'])
        parts, available = [], []
        for i, t in enumerate(self.flat.order):
            rows = types == i
            if rows.any():
                center[rows] = self._content(t, ids[rows] - self.flat.offsets[t])
            neighbors = getattr(self, f'neighbors_{i}')[ids]
            valid = neighbors[:, 0] >= 0
            pooled = torch.zeros_like(center)
            if valid.any():
                content = self._content(t, neighbors[valid])
                hidden, _ = self.aggregate[t](content)
                pooled[valid] = hidden.mean(1)
            parts.append(pooled)
            available.append(valid)
        candidates = torch.stack([center] + parts, dim=1)
        mask = torch.stack([torch.ones_like(types, dtype=torch.bool)] + available, dim=1)
        pair = torch.cat((center[:, None].expand_as(candidates), candidates), dim=-1)
        score = F.leaky_relu((pair * self.attention(types)[:, None]).sum(-1))
        return (score.masked_fill(~mask, -torch.inf).softmax(1)[:, :, None] * candidates).sum(1)

    def embed_nodes(self, node_type, index):
        return self._embed_global(index + self.flat.offsets[node_type])

    def embed(self, index=None):
        if index is None:
            index = torch.arange(self.flat.sizes[self.target_type], device=self.boundaries.device)
        return self.embed_nodes(self.target_type, index)

    def ssl_batches(self):
        return walk_pairs(self.adj, self.params, self.rng)

    def ssl_loss(self, batch=None):
        if batch is None:
            batch = next(self.ssl_batches())
        src, pos = [torch.as_tensor(x, device=self.boundaries.device) for x in batch]
        neg, valid = typed_negatives(pos, self.boundaries, self.params['negatives'])
        ids, inv = torch.cat((src, pos, neg.flatten())).unique(return_inverse=True)
        z = self._embed_global(ids)
        a, b, c = inv.split([len(src), len(pos), neg.numel()])
        positive = (z[a] * z[b]).sum(-1)
        negative = (z[a, None] * z[c.reshape_as(neg)]).sum(-1)
        return (F.softplus(-positive) + (F.softplus(negative) * valid).sum(1)).mean()


def build(ctx):
    return HetGNN(ctx)
