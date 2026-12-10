from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import scatter, softmax

from hgnn.models.common import (BaselineContext, BaselineModel, TypeInput, collapse,
                              l2_normalize, select)

TASKS = ('node_classification', 'link_prediction')


class SimpleHGNConv(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(self, edge_feats: int, num_etypes: int, in_feats: int, out_feats: int,
                 heads: int, feat_drop: float = 0.0, attn_drop: float = 0.0,
                 negative_slope: float = 0.2, residual: bool = False,
                 activation=None, alpha: float = 0.0) -> None:
        super().__init__()
        self.heads, self.out_feats, self.edge_feats = heads, out_feats, edge_feats
        self.edge_emb = nn.Embedding(num_etypes, edge_feats)
        self.fc = nn.Linear(in_feats, out_feats * heads, bias=False)
        self.fc_e = nn.Linear(edge_feats, edge_feats * heads, bias=False)
        self.attn_l = nn.Parameter(torch.empty(1, heads, out_feats))
        self.attn_r = nn.Parameter(torch.empty(1, heads, out_feats))
        self.attn_e = nn.Parameter(torch.empty(1, heads, edge_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.negative_slope = negative_slope
        if residual:
            self.res_fc = (nn.Linear(in_feats, heads * out_feats, bias=False)
                           if in_feats != out_feats else nn.Identity())
        else:
            self.res_fc = None
        self.activation = activation
        self.alpha = alpha
        gain = nn.init.calculate_gain('relu')
        for w in (self.fc.weight, self.attn_l, self.attn_r, self.attn_e, self.fc_e.weight):
            nn.init.xavier_normal_(w, gain=gain)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor,
                res_attn: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        src, dst = edge_index
        n = x.size(0)
        h = self.feat_drop(x)
        feat = self.fc(h).view(-1, self.heads, self.out_feats)
        e_feat = self.fc_e(self.edge_emb(edge_type)).view(-1, self.heads, self.edge_feats)
        ee = (e_feat * self.attn_e).sum(-1)
        el = (feat * self.attn_l).sum(-1)
        er = (feat * self.attn_r).sum(-1)
        e = F.leaky_relu(el[src] + er[dst] + ee, self.negative_slope)
        a = self.attn_drop(softmax(e, dst, num_nodes=n))
        if res_attn is not None:
            a = a * (1 - self.alpha) + res_attn * self.alpha
        rst = scatter(feat[src] * a.unsqueeze(-1), dst, dim=0, dim_size=n, reduce='sum')
        if self.res_fc is not None:
            rst = rst + self.res_fc(h).view(n, -1, self.out_feats)
        if self.activation is not None:
            rst = self.activation(rst)
        return rst, a.detach()


class SimpleHGN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        hidden, heads, layers = p['hidden'], p['heads'], p['layers']
        self.graph = collapse(ctx.graph, self_loops=True)
        self.register_buffer('edge_index', self.graph.edge_index, persistent=False)
        self.register_buffer('edge_type', self.graph.edge_type, persistent=False)
        self.input = TypeInput(ctx, hidden, types=self.graph.order)
        self.link = not ctx.node_classification
        out_dim = hidden if self.link else ctx.num_classes
        last_heads = heads if self.link else 1
        residual = p['residual']
        kw = dict(feat_drop=p['dropout'], attn_drop=p['dropout'],
                  negative_slope=p['slope'], activation=F.elu, alpha=p['alpha'])
        ne = self.graph.num_edge_types
        self.layers = nn.ModuleList([SimpleHGNConv(p['edge_feats'], ne, hidden, hidden,
                                                   heads, residual=False, **kw)])
        for _ in range(1, layers):
            self.layers.append(SimpleHGNConv(p['edge_feats'], ne, hidden * heads, hidden,
                                             heads, residual=residual, **kw))
        kw['activation'] = None
        self.out = SimpleHGNConv(p['edge_feats'], ne, hidden * heads, out_dim, last_heads,
                                 residual=residual, **kw)
        self.out_res_attn = p['out_res_attn']

    def _forward(self):
        x = self.input()
        h = torch.cat([x[t] for t in self.graph.order])
        embs = [l2_normalize(h)]
        res_attn = None
        for layer in self.layers:
            h, res_attn = layer(h, self.edge_index, self.edge_type, res_attn)
            embs.append(l2_normalize(h.mean(1)))
            h = h.flatten(1)
        out, _ = self.out(h, self.edge_index, self.edge_type,
                          res_attn if self.out_res_attn else None)
        out = l2_normalize(out.mean(1))
        embs.append(out)
        return out, h, embs

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        out, _, _ = self._forward()
        return select(self.graph.slice(out, self.target_type), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        _, hidden, _ = self._forward()
        return select(self.graph.slice(hidden, self.target_type), index)

    def node_embeddings(self) -> Dict[str, Tensor]:
        _, _, embs = self._forward()
        return self.graph.split(torch.cat(embs, 1))


def build(ctx: BaselineContext) -> BaselineModel:
    return SimpleHGN(ctx)
