from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import scatter, softmax

from hgnn.models.common import (BaselineContext, BaselineModel, TypeInput, collapse,
                              metapaths_for)
from hgnn.models.magnn.instances import (MetapathInstances, base_relations,
                                       enumerate_instances)

TASKS = ('node_classification', 'link_prediction')


def rotate0(edata: Tensor, r_vec: Tensor, etypes: List[Optional[int]]) -> Tensor:
    r = F.normalize(r_vec, p=2, dim=2)
    r = torch.stack((r, r), dim=1)
    conj = r[:, 1].clone()
    conj[:, :, 1] = -conj[:, :, 1]
    r = torch.stack((r[:, 0], conj), dim=1).reshape(r_vec.size(0) * 2, r_vec.size(1), 2)
    m, length, dim = edata.shape
    e = edata.reshape(m, length, dim // 2, 2)
    final = [None] * length
    final[-1] = torch.stack((torch.ones(dim // 2, device=edata.device),
                             torch.zeros(dim // 2, device=edata.device)), -1)
    for i in range(length - 2, -1, -1):
        nxt = final[i + 1]
        if etypes[i] is not None:
            rv = r[etypes[i]]
            final[i] = torch.stack((nxt[:, 0] * rv[:, 0] - nxt[:, 1] * rv[:, 1],
                                    nxt[:, 0] * rv[:, 1] + nxt[:, 1] * rv[:, 0]), -1)
        else:
            final[i] = nxt
    rot = torch.stack(final)
    out_re = e[..., 0] * rot[:, :, 0] - e[..., 1] * rot[:, :, 1]
    out_im = e[..., 0] * rot[:, :, 1] + e[..., 1] * rot[:, :, 0]
    out = torch.stack((out_re, out_im), -1).reshape(m, length, dim)
    return out.mean(dim=1)


class MetapathSpecific(nn.Module):
    def __init__(self, etypes: List[Optional[int]], dim: int, heads: int,
                 attn_drop: float, alpha: float = 0.01) -> None:
        super().__init__()
        self.etypes, self.dim, self.heads = etypes, dim, heads
        self.attn = nn.Parameter(torch.empty(1, heads, dim))
        nn.init.xavier_normal_(self.attn, gain=1.414)
        self.alpha = alpha
        self.attn_drop = nn.Dropout(attn_drop) if attn_drop else nn.Identity()

    def forward(self, features: Tensor, nodes: Tensor, local: Tensor, n_targets: int,
                r_vec: Tensor) -> Tensor:
        hidden = rotate0(features[nodes], r_vec, self.etypes)
        eft = hidden.unsqueeze(1).expand(-1, self.heads, -1)
        a = F.leaky_relu((eft * self.attn).sum(-1), self.alpha)
        a = self.attn_drop(softmax(a, local, num_nodes=n_targets))
        out = scatter(eft * a.unsqueeze(-1), local, dim=0, dim_size=n_targets, reduce='sum')
        return out.reshape(n_targets, self.heads * self.dim)


class CenterTypeSpecific(nn.Module):
    def __init__(self, instances: List[MetapathInstances], dim: int, heads: int,
                 attn_vec_dim: int, attn_drop: float) -> None:
        super().__init__()
        self.metapath_layers = nn.ModuleList([
            MetapathSpecific(inst.etypes, dim, heads, attn_drop) for inst in instances])
        self.fc1 = nn.Linear(dim * heads, attn_vec_dim, bias=True)
        self.fc2 = nn.Linear(attn_vec_dim, 1, bias=False)
        nn.init.xavier_normal_(self.fc1.weight, gain=1.414)
        nn.init.xavier_normal_(self.fc2.weight, gain=1.414)

    def forward(self, features: Tensor, selected, n_targets: int, r_vec: Tensor) -> Tensor:
        outs = [F.elu(layer(features, nodes, local, n_targets, r_vec))
                for layer, (nodes, local) in zip(self.metapath_layers, selected)]
        beta = torch.cat([self.fc2(torch.tanh(self.fc1(o)).mean(0)) for o in outs])
        beta = F.softmax(beta, dim=0).view(-1, 1, 1)
        return (beta * torch.stack(outs)).sum(0)


class MAGNN(BaselineModel):
    partial_embeddings = True

    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden, heads = p['hidden'], p['heads']
        self.graph = collapse(ctx.graph, self_loops=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.feat_drop = nn.Dropout(p['dropout']) if p['dropout'] > 0 else nn.Identity()
        self.r_vec = nn.Parameter(torch.empty(len(base_relations(ctx.graph)), hidden // 2, 2))
        nn.init.xavier_normal_(self.r_vec, gain=1.414)
        self.instances: Dict[str, List[MetapathInstances]] = {}
        self.ctr = nn.ModuleDict()
        self.heads_out = nn.ModuleDict()
        out_dim = ctx.num_classes if ctx.node_classification else hidden
        for root in ctx.roots:
            insts = [enumerate_instances(ctx.graph, mp, self.graph.offsets, p['samples'],
                                         ctx.seed + i) for i, mp in enumerate(
                                             metapaths_for(ctx, root))]
            for i, inst in enumerate(insts):
                self.register_buffer(f'{root}_nodes_{i}', inst.nodes, persistent=False)
                self.register_buffer(f'{root}_ptr_{i}', inst.ptr, persistent=False)
            self.instances[root] = insts
            self.ctr[root] = CenterTypeSpecific(insts, hidden, heads, p['attn_vec_dim'],
                                                p['dropout'])
            fc = nn.Linear(hidden * heads, out_dim, bias=True)
            nn.init.xavier_normal_(fc.weight, gain=1.414)
            self.heads_out[root] = fc

    def _features(self) -> Tensor:
        x = self.input()
        return self.feat_drop(torch.cat([x[t] for t in self.graph.order]))

    def _selected(self, root: str, targets: Tensor):
        out = []
        for i, inst in enumerate(self.instances[root]):
            inst.nodes = getattr(self, f'{root}_nodes_{i}')
            inst.ptr = getattr(self, f'{root}_ptr_{i}')
            out.append(inst.select(targets))
        return out

    def _forward(self, root: str, targets: Tensor):
        feats = self._features()
        h = self.ctr[root](feats, self._selected(root, targets), targets.numel(), self.r_vec)
        return self.heads_out[root](h), h

    def _targets(self, root: str, index: Optional[Tensor]) -> Tensor:
        if index is not None:
            return index
        return torch.arange(self.graph.sizes[root], device=self.r_vec.device)

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return self._forward(self.target_type, self._targets(self.target_type, index))[0]

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        return self._forward(self.target_type, self._targets(self.target_type, index))[1]

    def embed_nodes(self, node_type: str, index: Tensor) -> Tensor:
        return self._forward(node_type, index)[0]

    def node_embeddings(self) -> Dict[str, Tensor]:
        return {r: self._forward(r, self._targets(r, None))[0] for r in self.roots}


def build(ctx: BaselineContext) -> BaselineModel:
    return MAGNN(ctx)
