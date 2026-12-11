"""Paper-guided HGNN-NHSA reconstruction (Sun et al., Neurocomputing 2025).

The public description specifies attribute completion, neighbor and high-order
subgraphs, and cross-attention. Concrete operators and loss weights below are
local choices, documented in the baseline configuration.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

from hgnn.models.common import (BaselineModel, TypeInput, collapse, metapath_matrix,
                                row_normalize, scipy_to_torch, select, symmetric_metapaths)

TASKS = ('node_classification',)


class NeighborAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.message = nn.Linear(d, d, bias=False)
        self.sender = nn.Linear(d, 1, bias=False)
        self.receiver = nn.Linear(d, 1, bias=False)

    def forward(self, source, target, edges):
        src, dst = edges
        values = self.message(source)
        score = self.sender(values)[src] + self.receiver(target)[dst]
        weight = softmax(F.leaky_relu(score, 0.2), dst, num_nodes=len(target))
        return torch.zeros_like(target).index_add_(0, dst, weight * values[src])


class HGNNNHSA(BaselineModel):
    def __init__(self, ctx):
        super().__init__(ctx)
        p, d = ctx.params, ctx.params['hidden']
        self.flat = collapse(ctx.graph)
        self.register_buffer('graph_edges', self.flat.edge_index, persistent=False)
        self.input = TypeInput(ctx, d, types=self.flat.order)
        self.encoder, self.decoder = NeighborAttention(d), NeighborAttention(d)
        self.reconstruct = nn.ModuleDict()
        for t, raw in ctx.features.items():
            valid = torch.isfinite(raw)
            self.register_buffer(f'observed_{t}', valid, persistent=False)
            setattr(self.input, f'x_{t}', torch.where(valid, raw, 0.0).float())
            self.reconstruct[t] = nn.Linear(d, raw.shape[1])
        self.relations = [et for et in ctx.edge_types if et[-1] == self.target_type]
        self.direct = nn.ModuleList(NeighborAttention(d) for _ in self.relations)
        for i, et in enumerate(self.relations):
            edges = ctx.graph[et].edge_index
            self.register_buffer(f'edges_{i}', edges, persistent=False)
            exists = edges[1].bincount(minlength=ctx.num_nodes[self.target_type]) > 0
            self.register_buffer(f'exists_{i}', exists, persistent=False)
        paths = symmetric_metapaths(ctx, self.target_type)
        self.high = nn.ModuleList(nn.Linear(d, d) for _ in paths)
        for i, path in enumerate(paths):
            mat = metapath_matrix(ctx.graph, path, binary=False)
            self.register_buffer(f'path_{i}', scipy_to_torch(row_normalize(mat)), persistent=False)
            self.register_buffer(f'reaches_{i}', torch.from_numpy(mat.getnnz(1) > 0), persistent=False)
        self.to_neighbor = nn.MultiheadAttention(d, p['heads'], dropout=p['dropout'], batch_first=True)
        self.to_high = nn.MultiheadAttention(d, p['heads'], dropout=p['dropout'], batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(3 * d, d), nn.ELU(), nn.Dropout(p['dropout']))
        self.classifier = nn.Linear(d, ctx.num_classes)
        self.reconstruction_weight = p['reconstruction_weight']

    def _complete(self, with_loss):
        initial = torch.cat(list(self.input().values()))
        latent = F.elu(self.encoder(initial, initial, self.graph_edges) + initial)
        decoded = self.flat.split(F.elu(self.decoder(latent, latent, self.graph_edges)))
        known = self.flat.split(initial)
        loss = []
        for t, head in self.reconstruct.items():
            mask = getattr(self, f'observed_{t}')
            if with_loss and mask.any():
                loss.append(F.mse_loss(head(decoded[t])[mask], self.input.raw(t)[mask]))
            # Combine observed attributes and graph-decoded content. For an
            # entirely unobserved type only the decoder supplies the features.
            decoded[t] = decoded[t] + known[t] * mask.any(1, keepdim=True)
        auxiliary = torch.stack(loss).mean() if loss else initial.new_zeros(())
        return decoded, auxiliary

    def _encode(self, index, with_loss=False):
        x, loss = self._complete(with_loss)
        target = x[self.target_type]
        center = select(target, index)
        direct, higher = [center], [center]
        present = torch.ones(len(center), dtype=torch.bool, device=center.device)
        valid_direct, valid_high = [present], [present]
        for i, (et, layer) in enumerate(zip(self.relations, self.direct)):
            msg = layer(x[et[0]], target, getattr(self, f'edges_{i}'))
            direct.append(select(msg, index))
            valid_direct.append(select(getattr(self, f'exists_{i}'), index))
        for i, layer in enumerate(self.high):
            pooled = torch.sparse.mm(getattr(self, f'path_{i}'), target)
            higher.append(F.elu(layer(select(pooled, index))))
            valid_high.append(select(getattr(self, f'reaches_{i}'), index))
        direct, higher = torch.stack(direct, 1), torch.stack(higher, 1)
        vd, vh = torch.stack(valid_direct, 1), torch.stack(valid_high, 1)
        near, _ = self.to_neighbor(higher, direct, direct, key_padding_mask=~vd, need_weights=False)
        far, _ = self.to_high(direct, higher, higher, key_padding_mask=~vh, need_weights=False)
        near = (near * vh[:, :, None]).sum(1) / vh.sum(1, keepdim=True)
        far = (far * vd[:, :, None]).sum(1) / vd.sum(1, keepdim=True)
        return self.fuse(torch.cat((center, near, far), -1)), loss

    def embed(self, index=None):
        return self._encode(index)[0]

    def logits(self, index=None):
        return self.classifier(self.embed(index))

    def classification_loss(self, index, labels):
        z, reconstruction = self._encode(index, with_loss=True)
        return F.cross_entropy(self.classifier(z), labels) + self.reconstruction_weight * reconstruction


def build(ctx):
    return HGNNNHSA(ctx)
