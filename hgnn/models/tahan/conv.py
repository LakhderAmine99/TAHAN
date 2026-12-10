from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import degree, softmax

_ACTIVATIONS = {
    'relu': F.relu,
    'leaky_relu': F.leaky_relu,
    'elu': F.elu,
    'identity': lambda x: x,
}


# pylint: disable=abstract-method,arguments-differ
class TypeSpecificAttentionAggregator(MessagePassing):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        out_channels: int,
        heads: int = 1,
        negative_slope: float = 0.2,
        dropout: float = 0.6,
        uniform: bool = False,
        activation: str = 'relu',
    ) -> None:
        super().__init__(aggr='add', node_dim=0)
        if out_channels % heads != 0:
            raise ValueError(f'out_channels={out_channels} is not divisible '
                             f'by heads={heads}')
        self.out_channels = out_channels
        self.heads = heads
        self.dim = out_channels // heads
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.uniform = uniform
        self.activation = activation
        self.att_dst = nn.Parameter(torch.empty(1, heads, self.dim))
        self.att_src = nn.Parameter(torch.empty(1, heads, self.dim))
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.xavier_uniform_(self.att_src)

    def forward(
        self,
        h_target: Tensor,
        h_neighbor: Tensor,
        edge_index: Tensor,
        return_attention: bool = False,
    ):
        num_targets = h_target.size(0)
        row, col = edge_index[0], edge_index[1]
        if self.uniform:
            deg = degree(row, num_targets, dtype=h_target.dtype)
            alpha = (1.0 / deg.clamp(min=1.0))[row]
            alpha = alpha.view(-1, 1).expand(-1, self.heads)
            attention = alpha
        else:
            a_dst = (h_target * self.att_dst).sum(-1)
            a_src = (h_neighbor * self.att_src).sum(-1)
            e = F.leaky_relu(a_dst[row] + a_src[col], self.negative_slope)
            attention = softmax(e, row, num_nodes=num_targets)
            alpha = F.dropout(attention, p=self.dropout, training=self.training)
        out = self.propagate(edge_index.flip(0), x=(h_neighbor, h_target),
                             alpha=alpha,
                             size=(h_neighbor.size(0), num_targets))
        out = _ACTIVATIONS[self.activation](out)
        out = out.reshape(num_targets, self.out_channels)
        if return_attention:
            return out, attention
        return out

    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.out_channels}, '
                f'heads={self.heads}, uniform={self.uniform})')


class TypeAwareAttentionAggregator(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        neighbor_types: List[str],
        fusion_channels: Optional[int] = None,
        readout: str = 'q',
        mean_only: bool = False,
    ) -> None:
        super().__init__()
        if readout not in ('q', 'scalar'):
            raise ValueError(f"readout must be 'q' or 'scalar', got {readout!r}")
        self.neighbor_types = list(neighbor_types)
        self.readout = readout
        self.mean_only = mean_only
        self.fusion_channels = 1 if readout == 'scalar' else (fusion_channels or out_channels)
        self.k = nn.ModuleDict({
            t: nn.Linear(in_channels + out_channels, self.fusion_channels, bias=True)
            for t in self.neighbor_types
        })
        self.q = (nn.Parameter(torch.empty(1, self.fusion_channels))
                  if readout == 'q' else None)
        self.reset_parameters()

    def reset_parameters(self):
        for lin in self.k.values():
            lin.reset_parameters()
        if self.q is not None:
            nn.init.xavier_uniform_(self.q)

    def forward(self, h_input: Tensor, h_types: Dict[str, Tensor]
                ) -> Tuple[Tensor, Tensor]:
        stacked = torch.stack([h_types[t] for t in self.neighbor_types], dim=1)
        if self.mean_only:
            beta = stacked.new_full(stacked.shape[:2], 1.0 / stacked.size(1))
        else:
            scores = []
            for t in self.neighbor_types:
                e = torch.tanh(self.k[t](torch.cat([h_input, h_types[t]], -1)))
                scores.append((e * self.q).sum(-1) if self.q is not None else e.squeeze(-1))
            beta = torch.softmax(torch.stack(scores, dim=1), dim=1)
        z = (beta.unsqueeze(-1) * stacked).sum(1)
        return z, beta

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(types={self.neighbor_types}, '
                f'r={self.fusion_channels}, readout={self.readout!r}, '
                f'mean_only={self.mean_only})')


# pylint: disable=too-many-instance-attributes
class TAHANConv(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        in_channels: Dict[str, int],
        out_channels: int,
        target_type: str,
        neighbor_types: List[str],
        heads: int = 1,
        negative_slope: float = 0.2,
        dropout: float = 0.6,
        fusion_channels: Optional[int] = None,
        fusion_readout: str = 'q',
        uniform_type_specific: bool = False,
        mean_type_aware: bool = False,
        normalize: bool = True,
        activation: str = 'relu',
    ) -> None:
        super().__init__()
        self.in_channels = dict(in_channels)
        self.out_channels = out_channels
        self.target_type = target_type
        self.neighbor_types = sorted(neighbor_types)
        self.heads = heads
        self.dim = out_channels // heads
        self.normalize = normalize

        used = {target_type, *self.neighbor_types}
        missing = used - set(self.in_channels)
        if missing:
            raise ValueError(f'in_channels has no entry for {sorted(missing)}')
        self.type_proj = nn.ModuleDict({
            t: nn.Linear(self.in_channels[t], out_channels, bias=False)
            for t in sorted(used)
        })
        self.type_specific_attn_aggr = nn.ModuleDict({
            t: TypeSpecificAttentionAggregator(
                out_channels, heads, negative_slope, dropout,
                uniform=uniform_type_specific, activation=activation)
            for t in self.neighbor_types
        })
        self.type_aware_attn_aggr = TypeAwareAttentionAggregator(
            in_channels=self.in_channels[target_type],
            out_channels=out_channels,
            neighbor_types=self.neighbor_types,
            fusion_channels=fusion_channels,
            readout=fusion_readout,
            mean_only=mean_type_aware,
        )

    def reset_parameters(self):
        for lin in self.type_proj.values():
            lin.reset_parameters()
        for agg in self.type_specific_attn_aggr.values():
            agg.reset_parameters()
        self.type_aware_attn_aggr.reset_parameters()

    def fusion_parameters(self) -> List[nn.Parameter]:
        return list(self.type_aware_attn_aggr.parameters())

    def forward(
        self,
        x_target: Tensor,
        x_neighbor_dict: Dict[str, Tensor],
        edge_index_dict: Dict[str, Tensor],
        return_attention: bool = False,
    ):
        num_targets = x_target.size(0)
        h_target = self.type_proj[self.target_type](x_target)
        h_target = h_target.view(num_targets, self.heads, self.dim)

        h_types, alphas = {}, {}
        for t in self.neighbor_types:
            x_nbr = x_neighbor_dict[t]
            h_nbr = self.type_proj[t](x_nbr).view(-1, self.heads, self.dim)
            out = self.type_specific_attn_aggr[t](
                h_target, h_nbr, edge_index_dict[t], return_attention=return_attention)
            if return_attention:
                out, alphas[t] = out
            h_types[t] = out

        z, beta = self.type_aware_attn_aggr(x_target, h_types)
        if self.normalize:
            z = F.normalize(z, p=2.0, dim=-1)
        if return_attention:
            return z, {'alpha': alphas, 'beta': beta,
                       'neighbor_types': list(self.neighbor_types)}
        return z

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(target={self.target_type!r}, '
                f'neighbor_types={self.neighbor_types}, out={self.out_channels}, '
                f'heads={self.heads}, normalize={self.normalize})')
