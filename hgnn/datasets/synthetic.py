import torch
from torch_geometric.data import HeteroData

from hgnn.datasets.base import (LinkPredictionDataset, NodeClassificationDataset,
                                add_reverse_edges)


def _bipartite(n_src: int, n_dst: int, per_src: int, gen: torch.Generator,
               group_src=None, group_dst=None, p_same: float = 0.8) -> torch.Tensor:
    src = torch.arange(n_src).repeat_interleave(per_src)
    dst = torch.randint(0, n_dst, (src.numel(),), generator=gen)
    if group_src is not None:
        n_groups = int(group_dst.max()) + 1
        same = torch.rand(src.numel(), generator=gen) < p_same
        for g in range(n_groups):
            pool = torch.nonzero(group_dst == g).view(-1)
            if pool.numel() == 0:
                continue
            sel = same & (group_src[src] == g)
            dst[sel] = pool[torch.randint(0, pool.numel(), (int(sel.sum()),), generator=gen)]
    ei = torch.unique(torch.stack([src, dst]), dim=1)
    return ei


def synthetic_node_classification(seed: int = 0, n_author: int = 120,
                                  n_paper: int = 300, n_conf: int = 6,
                                  n_term: int = 40, num_classes: int = 3,
                                  feat_dim: int = 16) -> NodeClassificationDataset:
    gen = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n_author,), generator=gen)
    paper_group = torch.randint(0, num_classes, (n_paper,), generator=gen)
    conf_group = torch.arange(n_conf) % num_classes
    data = HeteroData()
    for t, n in [('author', n_author), ('paper', n_paper),
                 ('conference', n_conf), ('term', n_term)]:
        data[t].num_nodes = n
    ap = _bipartite(n_author, n_paper, 3, gen, y, paper_group)
    pc = _bipartite(n_paper, n_conf, 1, gen, paper_group, conf_group)
    pt = _bipartite(n_paper, n_term, 2, gen)
    data['author', 'to', 'paper'].edge_index = ap
    data['paper', 'to', 'conference'].edge_index = pc
    data['paper', 'to', 'term'].edge_index = pt
    data = add_reverse_edges(data)
    centers = torch.randn(num_classes, feat_dim, generator=gen)
    features = {
        'author': centers[y] + torch.randn(n_author, feat_dim, generator=gen),
        'paper': centers[paper_group] + torch.randn(n_paper, feat_dim, generator=gen),
        'term': torch.randn(n_term, 8, generator=gen),
    }
    labels = y.clone()
    labels[torch.rand(n_author, generator=gen) < 0.1] = -1
    return NodeClassificationDataset(
        name='synthetic', graph=data, target_type='author', labels=labels,
        num_classes=num_classes, features=features)


def synthetic_link_prediction(seed: int = 0, n_user: int = 80, n_artist: int = 200,
                              n_tag: int = 30) -> LinkPredictionDataset:
    gen = torch.Generator().manual_seed(seed)
    data = HeteroData()
    for t, n in [('user', n_user), ('artist', n_artist), ('tag', n_tag)]:
        data[t].num_nodes = n
    ua = _bipartite(n_user, n_artist, 6, gen)
    perm = torch.randperm(ua.size(1), generator=gen)
    n_test = ua.size(1) // 5
    test_pos, train_pos = ua[:, perm[:n_test]], ua[:, perm[n_test:]]
    data['user', 'r0', 'artist'].edge_index = train_pos
    data['user', 'r1', 'user'].edge_index = _bipartite(n_user, n_user, 2, gen)
    data['artist', 'r2', 'tag'].edge_index = _bipartite(n_artist, n_tag, 2, gen)
    data = add_reverse_edges(data)
    return LinkPredictionDataset(
        name='synthetic_lp', graph=data, target=('user', 'artist'),
        train_pos=train_pos, test_pos=test_pos,
        target_edge_types=[('user', 'r0', 'artist'), ('artist', 'rev_r0', 'user')],
        features={})
