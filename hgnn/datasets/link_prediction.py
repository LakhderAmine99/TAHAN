import os.path as osp
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import torch
from torch_geometric.data import HeteroData

from hgnn.datasets.base import LinkPredictionDataset, add_reverse_edges

PUBMED_TYPES = {0: 'gene', 1: 'disease', 2: 'chemical', 3: 'species'}
PUBMED_TARGET_LINK = 2
LASTFM_TYPES = {0: 'user', 1: 'artist', 2: 'tag'}
LASTFM_TARGET_LINK = 0

HGB_LP_FILES = ('node.dat', 'link.dat', 'link.dat.test')


def _read_nodes(path: str, type_names: Dict[int, str]):
    node_type, local = {}, {}
    counts = defaultdict(int)
    feats = defaultdict(list)
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            nid, nt = int(parts[0]), int(parts[2])
            node_type[nid] = nt
            local[nid] = counts[nt]
            counts[nt] += 1
            if len(parts) >= 4 and parts[3].strip():
                feats[nt].append(np.asarray(parts[3].split(','), dtype=np.float32))
    unknown = set(counts) - set(type_names)
    if unknown:
        raise ValueError(f'unknown node types {sorted(unknown)} in {path}')
    features = {}
    for nt, rows in feats.items():
        if len(rows) != counts[nt]:
            raise ValueError(f'node type {type_names[nt]} has features for only '
                             f'{len(rows)}/{counts[nt]} nodes')
        features[type_names[nt]] = torch.from_numpy(np.stack(rows))
    return node_type, local, dict(counts), features


def _read_links(path: str, node_type, local):
    buckets: Dict[Tuple[int, int, int], list] = defaultdict(lambda: ([], []))
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            s, d, lt = int(parts[0]), int(parts[1]), int(parts[2])
            key = (node_type[s], lt, node_type[d])
            buckets[key][0].append(local[s])
            buckets[key][1].append(local[d])
    return {k: torch.tensor(v, dtype=torch.long) for k, v in buckets.items()}


def load_hgb_link_prediction(folder: str, name: str, type_names: Dict[int, str],
                             target_link: int) -> LinkPredictionDataset:
    missing = [f for f in HGB_LP_FILES if not osp.exists(osp.join(folder, f))]
    if missing:
        raise FileNotFoundError(
            f'{name}: files {missing} not found in {folder}. Download the HGB '
            'link prediction data (https://github.com/THUDM/HGB, LP benchmark) '
            'and unzip it there.')
    node_type, local, counts, features = _read_nodes(osp.join(folder, 'node.dat'), type_names)
    links = _read_links(osp.join(folder, 'link.dat'), node_type, local)
    test_links = _read_links(osp.join(folder, 'link.dat.test'), node_type, local)

    data = HeteroData()
    for nt, n in sorted(counts.items()):
        data[type_names[nt]].num_nodes = n
    target = None
    for (st, lt, dt), ei in sorted(links.items()):
        et = (type_names[st], f'r{lt}', type_names[dt])
        data[et].edge_index = ei
        if lt == target_link:
            target = et
    if target is None:
        raise ValueError(f'{name}: target link type {target_link} not in link.dat')
    test = [ei for (_, lt, _), ei in test_links.items() if lt == target_link]
    if not test:
        raise ValueError(f'{name}: no test link of type {target_link}')
    test_pos = torch.cat(test, dim=1)
    train_pos = data[target].edge_index
    data = add_reverse_edges(data)
    target_edge_types = [target, (target[2], f'rev_{target[1]}', target[0])]
    return LinkPredictionDataset(
        name=name, graph=data, target=(target[0], target[2]),
        train_pos=train_pos, test_pos=test_pos,
        target_edge_types=target_edge_types, features=features)


def load_pubmed(root: str) -> LinkPredictionDataset:
    return load_hgb_link_prediction(osp.join(root, 'HGB_LP', 'PubMed'), 'pubmed',
                                    PUBMED_TYPES, PUBMED_TARGET_LINK)


def load_lastfm(root: str) -> LinkPredictionDataset:
    return load_hgb_link_prediction(osp.join(root, 'HGB_LP', 'LastFM'), 'lastfm',
                                    LASTFM_TYPES, LASTFM_TARGET_LINK)
