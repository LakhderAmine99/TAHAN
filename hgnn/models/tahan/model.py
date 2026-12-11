from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from torch import Tensor, nn

from hgnn.models.tahan.conv import TAHANConv


class InputEncoder(nn.Module):
    def __init__(self, num_nodes: Dict[str, int], features: Dict[str, Tensor],
                 embedding_dim: int = 64,
                 used_nodes: Optional[Dict[str, np.ndarray]] = None) -> None:
        super().__init__()
        self.num_nodes = dict(num_nodes)
        self.feature_types = sorted(features)
        self.embedding_dim = embedding_dim
        for t, x in features.items():
            self.register_buffer(f'x_{t}', x.float(), persistent=False)
        self.embeddings = nn.ModuleDict()
        for t, n in self.num_nodes.items():
            if t in features:
                continue
            if used_nodes is not None and t in used_nodes:
                ids = torch.as_tensor(used_nodes[t], dtype=torch.long)
                index = torch.full((n,), -1, dtype=torch.long)
                index[ids] = torch.arange(ids.numel())
                self.register_buffer(f'index_{t}', index, persistent=False)
                self.embeddings[t] = nn.Embedding(max(ids.numel(), 1), embedding_dim)
            else:
                self.embeddings[t] = nn.Embedding(n, embedding_dim)
        self.reset_parameters()

    def reset_parameters(self):
        for emb in self.embeddings.values():
            nn.init.xavier_uniform_(emb.weight)

    @property
    def in_channels(self) -> Dict[str, int]:
        out = {}
        for t in self.num_nodes:
            out[t] = (getattr(self, f'x_{t}').size(-1) if t in self.feature_types
                      else self.embedding_dim)
        return out

    def forward(self, node_type: str, ids: Tensor) -> Tensor:
        if node_type in self.feature_types:
            return getattr(self, f'x_{node_type}')[ids]
        index = getattr(self, f'index_{node_type}', None)
        if index is not None:
            ids = index[ids]
            if bool((ids < 0).any()):
                raise IndexError(f'{node_type} node outside the used-node table')
        return self.embeddings[node_type](ids)


def _to(batch: dict, device) -> dict:
    return {
        'target_ids': batch['target_ids'].to(device),
        'edges': {t: (ei.to(device), ids.to(device))
                  for t, (ei, ids) in batch['edges'].items()},
    }


class TAHANEncoder(nn.Module):
    def __init__(self, inputs: InputEncoder, target_type: str,
                 neighbor_types: List[str], hidden_channels: int, **conv_kwargs):
        super().__init__()
        self.inputs = inputs
        self.target_type = target_type
        self.conv = TAHANConv(
            in_channels=inputs.in_channels,
            out_channels=hidden_channels,
            target_type=target_type,
            neighbor_types=neighbor_types,
            **conv_kwargs,
        )

    def forward(self, batch: dict, return_attention: bool = False):
        device = next(self.conv.parameters()).device
        batch = _to(batch, device)
        x_target = self.inputs(self.target_type, batch['target_ids'])
        x_nbr, edges = {}, {}
        for t in self.conv.neighbor_types:
            if t in batch['edges']:
                ei, ids = batch['edges'][t]
            else:
                ei = torch.zeros(2, 0, dtype=torch.long, device=device)
                ids = torch.zeros(0, dtype=torch.long, device=device)
            x_nbr[t] = self.inputs(t, ids)
            edges[t] = ei
        return self.conv(x_target, x_nbr, edges, return_attention=return_attention)


def build_mlp(in_channels: int, out_channels: int, hidden: int = 128,
              layers: int = 2, dropout: float = 0.5) -> nn.Sequential:
    mods: List[nn.Module] = []
    width = in_channels
    for _ in range(layers):
        mods += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
        width = hidden
    mods.append(nn.Linear(width, out_channels))
    return nn.Sequential(*mods)


class TAHAN(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        num_nodes: Dict[str, int],
        features: Dict[str, Tensor],
        target_type: str,
        neighbor_types: List[str],
        num_classes: int,
        hidden_channels: int = 256,
        heads: int = 8,
        negative_slope: float = 0.2,
        attn_dropout: float = 0.6,
        fusion_channels: Optional[int] = None,
        fusion_readout: str = 'q',
        uniform_type_specific: bool = False,
        mean_type_aware: bool = False,
        normalize: bool = True,
        activation: str = 'relu',
        embedding_dim: int = 64,
        mlp_hidden: int = 128,
        mlp_layers: int = 2,
        mlp_dropout: float = 0.5,
        used_nodes: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__()
        self.inputs = InputEncoder(num_nodes, features, embedding_dim, used_nodes)
        self.encoder = TAHANEncoder(
            self.inputs, target_type, neighbor_types, hidden_channels,
            heads=heads, negative_slope=negative_slope, dropout=attn_dropout,
            fusion_channels=fusion_channels, fusion_readout=fusion_readout,
            uniform_type_specific=uniform_type_specific,
            mean_type_aware=mean_type_aware, normalize=normalize,
            activation=activation)
        self.classifier = build_mlp(hidden_channels, num_classes, mlp_hidden,
                                    mlp_layers, mlp_dropout)

    def embed(self, batch: dict, return_attention: bool = False):
        return self.encoder(batch, return_attention=return_attention)

    def forward(self, batch: dict) -> Tensor:
        return self.classifier(self.embed(batch))

    def fusion_parameters(self) -> List[nn.Parameter]:
        return self.encoder.conv.fusion_parameters()

    def parameter_groups(self, weight_decay: float, fusion_weight_decay: float = 0.0):
        return _parameter_groups(self, self.fusion_parameters(), weight_decay,
                                 fusion_weight_decay)


class DotDecoder(nn.Module):
    def forward(self, z_src: Tensor, z_dst: Tensor) -> Tensor:
        return (z_src * z_dst).sum(-1)


class DistMultDecoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rel = nn.Parameter(torch.ones(channels))

    def forward(self, z_src: Tensor, z_dst: Tensor) -> Tensor:
        return (z_src * self.rel * z_dst).sum(-1)


DECODERS = {'dot': DotDecoder, 'distmult': DistMultDecoder}


class TAHANLinkPredictor(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(
        self,
        num_nodes: Dict[str, int],
        features: Dict[str, Tensor],
        neighbor_types: Dict[str, List[str]],
        decoder: str = 'dot',
        hidden_channels: int = 64,
        heads: int = 8,
        negative_slope: float = 0.2,
        attn_dropout: float = 0.3,
        fusion_channels: Optional[int] = None,
        fusion_readout: str = 'q',
        uniform_type_specific: bool = False,
        mean_type_aware: bool = False,
        normalize: bool = True,
        activation: str = 'relu',
        embedding_dim: int = 64,
        used_nodes: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__()
        self.inputs = InputEncoder(num_nodes, features, embedding_dim, used_nodes)
        self.encoders = nn.ModuleDict({
            root: TAHANEncoder(
                self.inputs, root, types, hidden_channels,
                heads=heads, negative_slope=negative_slope, dropout=attn_dropout,
                fusion_channels=fusion_channels, fusion_readout=fusion_readout,
                uniform_type_specific=uniform_type_specific,
                mean_type_aware=mean_type_aware, normalize=normalize,
                activation=activation)
            for root, types in neighbor_types.items()
        })
        if decoder not in DECODERS:
            raise ValueError(f'unknown decoder {decoder!r}, use {sorted(DECODERS)}')
        self.decoder = (DECODERS[decoder](hidden_channels) if decoder == 'distmult'
                        else DECODERS[decoder]())

    def embed(self, root: str, batch: dict) -> Tensor:
        return self.encoders[root](batch)

    def score(self, z_src: Tensor, z_dst: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        return self.decoder(z_src[src], z_dst[dst])

    def fusion_parameters(self) -> List[nn.Parameter]:
        return [p for enc in self.encoders.values() for p in enc.conv.fusion_parameters()]

    def parameter_groups(self, weight_decay: float, fusion_weight_decay: float = 0.0):
        return _parameter_groups(self, self.fusion_parameters(), weight_decay,
                                 fusion_weight_decay)


def _parameter_groups(module: nn.Module, fusion: Iterable[nn.Parameter],
                      weight_decay: float, fusion_weight_decay: float):
    fusion_ids = {id(p) for p in fusion}
    rest = [p for p in module.parameters() if id(p) not in fusion_ids]
    fusion = [p for p in module.parameters() if id(p) in fusion_ids]
    groups = [{'params': rest, 'weight_decay': weight_decay, 'name': 'default'}]
    if fusion:
        groups.append({'params': fusion, 'weight_decay': fusion_weight_decay,
                       'name': 'type_aware_fusion'})
    return groups
