import math
from typing import Dict, List, Optional

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter, softmax

from hgnn.models.common import BaselineContext, BaselineModel, TypeInput, select

TASKS = ('node_classification', 'link_prediction')


class HGTLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, node_types: List[str],
                 relations: List[tuple], heads: int, dropout: float = 0.2,
                 use_norm: bool = False) -> None:
        super().__init__()
        self.node_types = list(node_types)
        self.relations = list(relations)
        self.out_dim = out_dim
        self.heads = heads
        self.d_k = out_dim // heads
        self.sqrt_dk = math.sqrt(self.d_k)
        self.use_norm = use_norm
        self.k_lin = nn.ModuleDict({t: nn.Linear(in_dim, out_dim) for t in node_types})
        self.q_lin = nn.ModuleDict({t: nn.Linear(in_dim, out_dim) for t in node_types})
        self.v_lin = nn.ModuleDict({t: nn.Linear(in_dim, out_dim) for t in node_types})
        self.a_lin = nn.ModuleDict({t: nn.Linear(out_dim, out_dim) for t in node_types})
        self.norms = nn.ModuleDict({t: nn.LayerNorm(out_dim) for t in node_types}) \
            if use_norm else None
        r = len(relations)
        self.relation_pri = nn.Parameter(torch.ones(r, heads))
        self.relation_att = nn.Parameter(torch.empty(r, heads, self.d_k, self.d_k))
        self.relation_msg = nn.Parameter(torch.empty(r, heads, self.d_k, self.d_k))
        self.skip = nn.Parameter(torch.ones(len(node_types)))
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.relation_att)
        nn.init.xavier_uniform_(self.relation_msg)

    def forward(self, h: Dict[str, Tensor], edges: Dict[tuple, Tensor]) -> Dict[str, Tensor]:
        shape = (-1, self.heads, self.d_k)
        k = {t: self.k_lin[t](x).view(shape) for t, x in h.items()}
        q = {t: self.q_lin[t](x).view(shape) for t, x in h.items()}
        v = {t: self.v_lin[t](x).view(shape) for t, x in h.items()}
        acc: Dict[str, List[Tensor]] = {t: [] for t in self.node_types}
        for r, rel in enumerate(self.relations):
            s, _, d = rel
            src, dst = edges[rel]
            n_dst = h[d].size(0)
            key = torch.einsum('ehd,hdf->ehf', k[s][src], self.relation_att[r])
            att = (q[d][dst] * key).sum(-1) * self.relation_pri[r] / self.sqrt_dk
            val = torch.einsum('ehd,hdf->ehf', v[s][src], self.relation_msg[r])
            att = softmax(att, dst, num_nodes=n_dst)
            out = scatter(att.unsqueeze(-1) * val, dst, dim=0, dim_size=n_dst, reduce='sum')
            acc[d].append(out.reshape(n_dst, self.out_dim))
        new = {}
        for i, t in enumerate(self.node_types):
            agg = torch.stack(acc[t]).mean(0) if acc[t] else torch.zeros_like(h[t])
            alpha = torch.sigmoid(self.skip[i])
            out = self.a_lin[t](agg) * alpha + h[t] * (1 - alpha)
            new[t] = self.drop(self.norms[t](out) if self.use_norm else out)
        return new


class HGT(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden = p['hidden']
        self.relations = ctx.edge_types
        for i, rel in enumerate(self.relations):
            self.register_buffer(f'edge_{i}', ctx.graph[rel].edge_index.long(),
                                 persistent=False)
        self.input = TypeInput(ctx, hidden, init='default')
        self.layers = nn.ModuleList([
            HGTLayer(hidden, hidden, ctx.node_types, self.relations, p['heads'],
                     p['dropout'], p['use_norm']) for _ in range(p['layers'])])
        self.out = nn.Linear(hidden, ctx.num_classes) if ctx.node_classification else None

    def _hidden(self) -> Dict[str, Tensor]:
        h = {t: torch.tanh(x) for t, x in self.input().items()}
        edges = {rel: getattr(self, f'edge_{i}') for i, rel in enumerate(self.relations)}
        for layer in self.layers:
            h = layer(h, edges)
        return h

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self.out(self._hidden()[self.target_type]), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self._hidden()[self.target_type], index)

    def node_embeddings(self) -> Dict[str, Tensor]:
        return self._hidden()


def build(ctx: BaselineContext) -> BaselineModel:
    return HGT(ctx)
