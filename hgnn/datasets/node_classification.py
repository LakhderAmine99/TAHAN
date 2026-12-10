import os.path as osp

import numpy as np
import torch
from torch_geometric.data import HeteroData

from hgnn.datasets.base import NodeClassificationDataset, label_vector


def _features(data: HeteroData) -> dict:
    return {t: data[t].x for t in data.node_types if 'x' in data[t]}


def _strip(data: HeteroData) -> HeteroData:
    out = HeteroData()
    for t in data.node_types:
        out[t].num_nodes = data[t].num_nodes
    for et in data.edge_types:
        out[et].edge_index = data[et].edge_index
    return out


def load_dblp(root: str) -> NodeClassificationDataset:
    from torch_geometric.datasets import DBLP  # pylint: disable=import-outside-toplevel
    data = DBLP(osp.join(root, 'DBLP'))[0]
    y = data['author'].y
    return NodeClassificationDataset(
        name='dblp', graph=_strip(data), target_type='author',
        labels=y.long(), num_classes=int(y.max()) + 1, features=_features(data))


def load_imdb(root: str) -> NodeClassificationDataset:
    from torch_geometric.datasets import IMDB  # pylint: disable=import-outside-toplevel
    data = IMDB(osp.join(root, 'IMDB'))[0]
    y = data['movie'].y
    return NodeClassificationDataset(
        name='imdb', graph=_strip(data), target_type='movie',
        labels=y.long(), num_classes=int(y.max()) + 1, features=_features(data))


def load_acm(root: str) -> NodeClassificationDataset:
    from torch_geometric.datasets import HGBDataset  # pylint: disable=import-outside-toplevel
    data = HGBDataset(osp.join(root, 'HGB'), 'acm')[0]
    y = data['paper'].y
    return NodeClassificationDataset(
        name='acm', graph=_strip(data), target_type='paper',
        labels=y.long(), num_classes=int(y.max()) + 1, features=_features(data))


AMINER_FILES = ('pa.txt', 'pr.txt', 'labels.npy')


def load_aminer(root: str) -> NodeClassificationDataset:
    folder = osp.join(root, 'AMinerHeCo')
    missing = [f for f in AMINER_FILES if not osp.exists(osp.join(folder, f))]
    if missing:
        raise FileNotFoundError(
            f'AMiner (HeCo) files {missing} not found in {folder}. Download '
            'data/aminer from https://github.com/liun-online/HeCo and copy '
            'pa.txt, pr.txt and labels.npy into that folder.')
    pa = np.loadtxt(osp.join(folder, 'pa.txt'), dtype=np.int64).T
    pr = np.loadtxt(osp.join(folder, 'pr.txt'), dtype=np.int64).T
    y = np.load(osp.join(folder, 'labels.npy'))
    if y.ndim > 1:
        y = y.argmax(-1)
    n_paper = int(y.shape[0])
    n_author = int(pa[1].max()) + 1
    n_ref = int(pr[1].max()) + 1

    data = HeteroData()
    data['paper'].num_nodes = n_paper
    data['author'].num_nodes = n_author
    data['reference'].num_nodes = n_ref
    pa_t, pr_t = torch.from_numpy(pa), torch.from_numpy(pr)
    data['paper', 'to', 'author'].edge_index = pa_t
    data['author', 'to', 'paper'].edge_index = pa_t.flip(0)
    data['paper', 'to', 'reference'].edge_index = pr_t
    data['reference', 'to', 'paper'].edge_index = pr_t.flip(0)
    labels = torch.from_numpy(y).long()
    return NodeClassificationDataset(
        name='aminer', graph=data, target_type='paper', labels=labels,
        num_classes=int(labels.max()) + 1, features={})


def load_aminer_large(root: str) -> NodeClassificationDataset:
    from torch_geometric.datasets import AMiner  # pylint: disable=import-outside-toplevel
    data = AMiner(osp.join(root, 'AMiner'))[0]
    n_author = data['author'].num_nodes
    labels = label_vector(n_author, data['author'].y_index, data['author'].y)
    return NodeClassificationDataset(
        name='aminer_large', graph=_strip(data), target_type='author',
        labels=labels, num_classes=int(data['author'].y.max()) + 1, features={})
