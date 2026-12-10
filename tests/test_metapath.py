import numpy as np
import pytest
import scipy.sparse as sp
import torch
from torch_geometric.data import HeteroData

from hgnn.datasets.base import add_reverse_edges
from hgnn.models.tahan.neighborhood import TAHAN_REL, MetaPathTransform, bernoulli_sample
from hgnn.transforms.metapath import metapath_name, parse_metapath


@pytest.fixture
def toy():
    data = HeteroData()
    data['author'].num_nodes = 3
    data['paper'].num_nodes = 3
    data['conference'].num_nodes = 2
    data['author', 'to', 'paper'].edge_index = torch.tensor([[0, 1, 1, 2], [0, 0, 1, 2]])
    data['paper', 'to', 'conference'].edge_index = torch.tensor([[0, 1, 2], [0, 0, 1]])
    return add_reverse_edges(data)


def dense(m):
    return np.asarray(m.todense())


def test_parse_metapath():
    assert parse_metapath('author-paper-author') == [('author', 'paper'), ('paper', 'author')]
    assert metapath_name(['author', 'paper', 'conference', 'paper', 'author']) == 'APCPA'
    steps = [('a', 'to', 'p'), ('p', 'rev_to', 'a')]
    assert parse_metapath(steps) == steps
    with pytest.raises(ValueError):
        parse_metapath([('a', 'to', 'p'), ('c', 'to', 'a')])


def test_every_prefix_and_merge(toy):
    tr = MetaPathTransform(['author-paper-author', 'author-paper-conference-paper-author'],
                           max_sampled_neighbors=None, keep_merged=True)
    nb = tr.neighborhoods(toy)['author']
    assert nb.neighbor_types == ['author', 'conference', 'paper']

    w_ap = dense(tr.merged[('author', 'paper')])
    np.testing.assert_array_equal(w_ap, [[3, 1, 0], [3, 3, 0], [0, 0, 3]])
    w_aa = dense(tr.merged[('author', 'author')])
    np.testing.assert_array_equal(w_aa, [[2, 2, 0], [2, 2, 0], [0, 0, 2]])
    w_ac = dense(tr.merged[('author', 'conference')])
    np.testing.assert_array_equal(w_ac, [[1, 0], [1, 0], [0, 1]])

    np.testing.assert_array_equal(dense(nb.adj['paper']), (w_ap > 0).astype(np.float32))
    assert set(np.unique(nb.adj['paper'].data)) == {1.0}
    assert all(nb.adj['author'][i, i] == 1 for i in range(3))


def test_without_direct_neighbors(toy):
    tr = MetaPathTransform(['author-paper-author'], None, with_direct_neighbors=False)
    nb = tr.neighborhoods(toy)['author']
    assert nb.neighbor_types == ['author']


def test_transform_writes_edge_types(toy):
    out = MetaPathTransform(['author-paper-conference'], None,
                            drop_original_edge_types=True)(toy)
    assert set(out.edge_types) == {('author', TAHAN_REL, 'paper'),
                                   ('author', TAHAN_REL, 'conference')}
    ei = out['author', TAHAN_REL, 'conference'].edge_index
    assert ei.tolist() == [[0, 1, 2], [0, 0, 1]]


def test_bernoulli_expected_size():
    rng = np.random.default_rng(0)
    deg = np.array([1000, 50, 5])
    rows = np.repeat(np.arange(3), deg)
    cols = np.concatenate([np.arange(d) for d in deg])
    w = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(3, 1000))
    kept = np.array([np.diff(bernoulli_sample(w, 100, rng).indptr) for _ in range(300)])
    assert abs(kept[:, 0].mean() - 100) < 3
    assert (kept[:, 1] == 50).all() and (kept[:, 2] == 5).all()
    assert kept[:, 0].std() > 0


def test_target_rows_and_intermediate_sampling(toy):
    tr = MetaPathTransform(['author-paper-conference-paper-author'], 50,
                           target_index=np.array([2]), sample_intermediate=True,
                           block_size=1, seed=0)
    nb = tr.neighborhoods(toy)['author']
    for a in nb.adj.values():
        assert a.shape[0] == 3
        assert np.diff(a.indptr)[:2].sum() == 0
    assert dense(nb.adj['author'])[2].tolist() == [0, 0, 1]
    assert tr.stats['num_target_rows'] == 1


def test_seed_reproducible(toy):
    a = MetaPathTransform(['author-paper-author'], 1, seed=3).neighborhoods(toy)['author']
    b = MetaPathTransform(['author-paper-author'], 1, seed=3).neighborhoods(toy)['author']
    for t in a.adj:
        assert (a.adj[t] != b.adj[t]).nnz == 0


def test_batch_gathers_local_indices(toy):
    nb = MetaPathTransform(['author-paper-author'], None).neighborhoods(toy)['author']
    batch = nb.batch(np.array([2, 0]))
    ei, ids = batch['edges']['paper']
    assert batch['target_ids'].tolist() == [2, 0]
    got = {(int(batch['target_ids'][r]), int(ids[c])) for r, c in ei.t().tolist()}
    assert got == {(2, 2), (0, 0)}


def test_missing_relation_raises(toy):
    with pytest.raises(KeyError):
        MetaPathTransform(['author-conference'], 5).neighborhoods(toy)
