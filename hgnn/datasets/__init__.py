from typing import Callable, Dict, Union

from hgnn.datasets.base import (LinkPredictionDataset, NodeClassificationDataset,
                                random_split)
from hgnn.datasets.link_prediction import load_lastfm, load_pubmed
from hgnn.datasets.node_classification import (load_acm, load_aminer,
                                               load_aminer_large, load_dblp,
                                               load_imdb)
from hgnn.datasets.synthetic import (synthetic_link_prediction,
                                     synthetic_node_classification)

Dataset = Union[NodeClassificationDataset, LinkPredictionDataset]

LOADERS: Dict[str, Callable[[str], Dataset]] = {
    'dblp': load_dblp,
    'imdb': load_imdb,
    'acm': load_acm,
    'aminer': load_aminer,
    'aminer_large': load_aminer_large,
    'pubmed': load_pubmed,
    'lastfm': load_lastfm,
    'synthetic': lambda root: synthetic_node_classification(),
    'synthetic_lp': lambda root: synthetic_link_prediction(),
}


def load_dataset(name: str, root: str = 'data') -> Dataset:
    key = name.lower().replace('-', '_')
    if key not in LOADERS:
        raise KeyError(f'unknown dataset {name!r}; available: {sorted(LOADERS)}')
    return LOADERS[key](root)


__all__ = ['LOADERS', 'Dataset', 'LinkPredictionDataset',
           'NodeClassificationDataset', 'load_dataset', 'random_split']
