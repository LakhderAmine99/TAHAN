from typing import Dict, List, Optional, Sequence

import scipy.sparse as sp
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from hgnn.models.common import (BaselineContext, BaselineModel, metapath_edge_index,
                                select, symmetric_metapaths)
from hgnn.models.han.conv import HANConv
from hgnn.models.tahan.neighborhood import MetaPathTransform
from hgnn.transforms.metapath import metapath_name, parse_metapath, relation_matrix

TASKS = ('node_classification',)


def metapath_adjacency(data: HeteroData, metapaths: Sequence,
                       target_index: Optional[np.ndarray] = None
                       ) -> Dict[tuple, Tensor]:
    out = {}
    for mp in metapaths:
        steps = parse_metapath(mp)
        head, tail = steps[0][0], steps[-1][-1]
        if head != tail:
            raise ValueError(f'HAN needs symmetric metapaths, got {mp}')
        acc = relation_matrix(data, steps[0])
        if target_index is not None:
            keep = sp.diags(np.isin(np.arange(acc.shape[0]), target_index).astype(np.float32))
            acc = keep @ acc
        for step in steps[1:]:
            acc = acc @ relation_matrix(data, step)
            acc.data[:] = 1.0
        coo = acc.tocoo()
        ei = torch.from_numpy(np.vstack([coo.col, coo.row]).astype(np.int64))
        out[(head, metapath_name(mp), head)] = ei
    return out


class HAN(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(self, in_channels: int, num_nodes: int, target_type: str,
                 metapath_names: List[str], num_classes: int,
                 hidden_channels: int = 128, heads: int = 8,
                 dropout: float = 0.6, embedding_dim: int = 64,
                 features: Optional[Tensor] = None) -> None:
        super().__init__()
        self.target_type = target_type
        if features is not None:
            self.register_buffer('x', features.float(), persistent=False)
            self.embedding = None
            in_channels = features.size(-1)
        else:
            self.x = None
            self.embedding = nn.Embedding(num_nodes, embedding_dim)
            in_channels = embedding_dim
        metadata = ([target_type],
                    [(target_type, name, target_type) for name in metapath_names])
        self.conv = HANConv(in_channels, hidden_channels, metadata=metadata,
                            heads=heads, dropout=dropout)
        self.lin = nn.Linear(hidden_channels, num_classes)

    def embed(self, edge_index_dict: Dict[tuple, Tensor]) -> Tensor:
        x = self.x if self.embedding is None else self.embedding.weight
        out = self.conv({self.target_type: x}, edge_index_dict)
        return out[self.target_type]

    def forward(self, edge_index_dict: Dict[tuple, Tensor]) -> Tensor:
        return self.lin(self.embed(edge_index_dict))

    def parameter_groups(self, weight_decay: float, fusion_weight_decay: float = 0.0):
        del fusion_weight_decay
        return [{'params': list(self.parameters()), 'weight_decay': weight_decay,
                 'name': 'default'}]


def sampled_metapath_edge_index(ctx: BaselineContext, metapath, k_max: int) -> Tensor:
    labeled = torch.nonzero(ctx.labels >= 0).view(-1).numpy()
    transform = MetaPathTransform([metapath], max_sampled_neighbors=k_max,
                                  with_direct_neighbors=False, target_index=labeled,
                                  sample_intermediate=True, seed=ctx.seed)
    nb = transform.neighborhoods(ctx.graph)[ctx.target_type]
    return nb.edge_index(ctx.target_type).flip(0)


class HANBaseline(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        tgt = ctx.target_type
        mps = symmetric_metapaths(ctx, tgt)
        edges: Dict[tuple, Tensor] = {}
        for mp in mps:
            key = (tgt, metapath_name(mp), tgt)
            edges[key] = (sampled_metapath_edge_index(ctx, mp, p['sampled_k_max'])
                          if p['sampled_k_max'] else metapath_edge_index(ctx.graph, mp))
        self.edge_keys = list(edges)
        for i, key in enumerate(self.edge_keys):
            self.register_buffer(f'edge_{i}', edges[key], persistent=False)
        self.net = HAN(in_channels=0, num_nodes=ctx.num_nodes[tgt], target_type=tgt,
                          metapath_names=[k[1] for k in self.edge_keys],
                          num_classes=ctx.num_classes,
                          hidden_channels=p['hidden'] * p['heads'], heads=p['heads'],
                          dropout=p['dropout'], embedding_dim=p['embedding_dim'],
                          features=ctx.features.get(tgt))
        self.feat_drop = p['dropout']

    def _edges(self) -> Dict[tuple, Tensor]:
        return {k: getattr(self, f'edge_{i}') for i, k in enumerate(self.edge_keys)}

    def _hidden(self) -> Tensor:
        net = self.net
        x = net.x if net.embedding is None else net.embedding.weight
        x = F.dropout(x, self.feat_drop, self.training)
        return net.conv({net.target_type: x}, self._edges())[net.target_type]

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self.net.lin(self._hidden()), index)

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        return select(self._hidden(), index)


def build(ctx: BaselineContext) -> BaselineModel:
    return HANBaseline(ctx)
