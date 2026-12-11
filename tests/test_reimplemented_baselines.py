import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from hgnn.config import load_config
from hgnn.datasets.synthetic import synthetic_link_prediction, synthetic_node_classification
from hgnn.models.common import BaselineContext, collapse
from hgnn.models.contrastive import CrossViewLoss, MetapathViews
from hgnn.models.mv_hgnn.views import auxiliary_views
from hgnn.models.registry import BASELINES, load_baseline
from hgnn.models.walks import walk_graph
from main import TrainRunner


@pytest.fixture(scope='module', autouse=True)
def single_thread_for_small_graphs():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('name,dataset', [
    ('hetgnn', 'synthetic'), ('mhnf', 'synthetic'), ('heco', 'synthetic'),
    ('gtc', 'synthetic'), ('mv_hgnn', 'synthetic'), ('hgnn_nhsa', 'synthetic'),
    ('hetgnn', 'synthetic_lp'), ('gatne', 'synthetic_lp'),
])
def test_train_validate_and_test(name, dataset):
    settings = [f'model.name={name}', 'device=cpu', 'runs=1', 'baseline.model.hidden=8',
                'baseline.train.epochs=1', 'clustering.n_init=1']
    if name in ('hetgnn', 'gatne'):
        settings.extend(['baseline.model.walks_per_node=1', 'baseline.model.walk_length=3',
                         'baseline.model.window=1', 'baseline.model.pair_batch=128'])
    if name == 'hetgnn':
        settings.append('baseline.model.rwr_visits=8')
    if name in ('heco', 'gtc', 'hetgnn'):
        settings.append('baseline.probe.epochs=2')
    if name == 'gtc':
        settings.extend(['baseline.model.layers=2', 'baseline.model.heads=3'])
    if name == 'mv_hgnn':
        settings.extend(['baseline.model.path_length=3', 'baseline.model.neighbors=5'])
    cfg = load_config(f'configs/{dataset}.yaml', settings)
    runner = TrainRunner(cfg, quiet=True)
    if dataset == 'synthetic':
        runner.dataset = synthetic_node_classification(n_author=28, n_paper=40, n_term=7)
        metrics = ['macro_f1', 'micro_f1', 'nmi', 'ari']
    else:
        runner.dataset = synthetic_link_prediction(n_user=16, n_artist=30, n_tag=8)
        if name == 'gatne':
            # Exercise both real attributes and a featureless node type in GATNE-I.
            runner.dataset.features['user'] = torch.eye(16)
        metrics = ['roc_auc', 'mrr']
    result, = runner.train()
    assert result['best_epoch'] == 1
    assert result['val'] and result['test']
    assert all(math.isfinite(result[metric]) for metric in metrics)


def test_chunked_multi_positive_loss_matches_dense_in_both_directions():
    views = SimpleNamespace(rowptr=torch.tensor([0, 2, 3, 5]),
                            columns=torch.tensor([0, 2, 1, 0, 2]))
    mask = torch.tensor([[True, False, True], [False, True, False], [True, False, True]])
    gen = torch.Generator().manual_seed(2)
    a = torch.randn(3, 4, generator=gen, requires_grad=True)
    b = torch.randn(3, 4, generator=gen, requires_grad=True)
    objective = CrossViewLoss(4, temperature=0.7, weight=0.3, chunk_size=2)
    objective.project = torch.nn.Identity()
    scores = F.normalize(a) @ F.normalize(b).T / 0.7

    def dense_loss(logits):
        return -(logits.softmax(1) * mask).sum(1).log().mean()

    expected = 0.3 * dense_loss(scores) + 0.7 * dense_loss(scores.T)
    actual = objective(a, b, views)
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, (a, b))
    for got, want in zip(grad, torch.autograd.grad(expected, (a, b))):
        torch.testing.assert_close(got, want)


@pytest.fixture
def graph_with_isolated_node():
    graph = HeteroData()
    graph['a'].num_nodes, graph['p'].num_nodes = 4, 1
    edges = torch.tensor([[0, 1, 2], [0, 0, 0]])
    graph['a', 'to', 'p'].edge_index = edges
    graph['p', 'rev_to', 'a'].edge_index = edges.flip(0)
    return BaselineContext(task='node_classification', graph=graph, features={'a': torch.eye(4)},
                           num_nodes={'a': 4, 'p': 1}, roots=['a'],
                           metapaths={'a': ['a-p-a']}, params={})


def test_positive_selection_caps_ties_and_handles_isolated_nodes(graph_with_isolated_node):
    ctx = graph_with_isolated_node
    heco = MetapathViews(ctx, positive_count=2)
    assert heco.rowptr.diff().tolist() == [2, 2, 2, 1]
    assert heco.columns[heco.rowptr[2]:heco.rowptr[3]].tolist() == [0, 2]
    assert heco.columns[-1].item() == 3
    gtc = MetapathViews(ctx, min_paths=2)
    assert gtc.columns.tolist() == [0, 1, 2, 3]


def test_blockwise_diffusion_matches_closed_form_pagerank(graph_with_isolated_node):
    ctx = graph_with_isolated_node
    ctx.params = dict(neighbors=5, view_block=2, restart=0.3, ppr_steps=100, ppr_tol=1e-8)
    flat = collapse(ctx.graph, self_loops=False)
    _, ppr = auxiliary_views(ctx, flat)
    adj = walk_graph(ctx.graph, flat, ctx.edge_types).toarray()
    inv = np.diag(1 / np.sqrt(adj.sum(1).clip(1, None)))
    dense = 0.3 * np.linalg.inv(np.eye(len(adj)) - 0.7 * inv @ adj @ inv)
    for t in flat.order:
        start = flat.offsets[t]
        expected = dense[:4, start:start + flat.sizes[t]]
        total = expected.sum(1, keepdims=True)
        expected = expected / np.where(total == 0, 1, total)
        np.testing.assert_allclose(ppr[t].toarray(), expected, atol=1e-6)


def test_registry_resolves_every_supported_real_dataset_config():
    for name in BASELINES:
        module = load_baseline(name)
        for task, datasets in [('node_classification', ('acm', 'dblp', 'imdb', 'aminer', 'aminer_large')),
                               ('link_prediction', ('pubmed', 'lastfm'))]:
            if task in module.TASKS:
                for dataset in datasets:
                    cfg = load_config(f'configs/{dataset}.yaml', [f'model.name={name}'])
                    assert cfg['baseline']['train']['epochs'] > 0
    with pytest.raises(ValueError, match='supports link_prediction'):
        load_baseline('gatne', 'node_classification')
