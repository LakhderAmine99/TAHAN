from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import HeteroData


@dataclass
class NodeClassificationDataset:
    name: str
    graph: HeteroData
    target_type: str
    labels: Tensor
    num_classes: int
    features: Dict[str, Tensor] = field(default_factory=dict)

    @property
    def num_nodes(self) -> Dict[str, int]:
        return {t: int(self.graph[t].num_nodes) for t in self.graph.node_types}

    @property
    def labeled_index(self) -> Tensor:
        return torch.nonzero(self.labels >= 0, as_tuple=False).view(-1)

    def summary(self) -> dict:
        rels = {'-'.join((s, r, d)): int(self.graph[(s, r, d)].edge_index.size(1))
                for s, r, d in self.graph.edge_types}
        return {
            'name': self.name,
            'task': 'node_classification',
            'target_type': self.target_type,
            'num_nodes': self.num_nodes,
            'features': {t: int(x.size(-1)) for t, x in self.features.items()},
            'relations': rels,
            'num_labeled': int(self.labeled_index.numel()),
            'num_classes': self.num_classes,
        }


@dataclass
class LinkPredictionDataset:
    name: str
    graph: HeteroData
    target: Tuple[str, str]
    train_pos: Tensor
    test_pos: Tensor
    target_edge_types: Sequence[tuple]
    features: Dict[str, Tensor] = field(default_factory=dict)

    @property
    def num_nodes(self) -> Dict[str, int]:
        return {t: int(self.graph[t].num_nodes) for t in self.graph.node_types}

    @property
    def symmetric(self) -> bool:
        return self.target[0] == self.target[1]

    def summary(self) -> dict:
        num_edges = sum(int(self.graph[et].edge_index.size(1)) for et in self.graph.edge_types)
        return {
            'name': self.name,
            'task': 'link_prediction',
            'target': list(self.target),
            'num_nodes': self.num_nodes,
            'features': {t: int(x.size(-1)) for t, x in self.features.items()},
            'num_message_passing_edges': num_edges,
            'num_train_pos': int(self.train_pos.size(1)),
            'num_test_pos': int(self.test_pos.size(1)),
        }


def random_split(index: Tensor, ratios: Sequence[float], seed: int
                 ) -> Dict[str, Tensor]:
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f'split ratios must be three numbers summing to 1, got {ratios}')
    gen = torch.Generator().manual_seed(int(seed))
    perm = index[torch.randperm(index.numel(), generator=gen)]
    n_train = int(round(ratios[0] * index.numel()))
    n_val = int(round(ratios[1] * index.numel()))
    return {
        'train': perm[:n_train].sort().values,
        'val': perm[n_train:n_train + n_val].sort().values,
        'test': perm[n_train + n_val:].sort().values,
    }


def add_reverse_edges(data: HeteroData) -> HeteroData:
    for src, rel, dst in list(data.edge_types):
        if rel.startswith('rev_'):
            continue
        rev = (dst, f'rev_{rel}', src)
        if rev not in data.edge_types:
            data[rev].edge_index = data[(src, rel, dst)].edge_index.flip(0)
    return data


def label_vector(num_nodes: int, index: Tensor, y: Tensor,
                 fill: Optional[int] = -1) -> Tensor:
    labels = torch.full((num_nodes,), fill, dtype=torch.long)
    labels[index] = y.long()
    return labels


def to_numpy(x) -> np.ndarray:
    return x.cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)
