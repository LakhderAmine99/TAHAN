import pytest
import torch
import torch.nn.functional as F
from torch_geometric.utils import softmax

from hgnn.datasets.synthetic import synthetic_node_classification
from hgnn.models.tahan import TAHAN
from hgnn.models.tahan.conv import (TAHANConv, TypeAwareAttentionAggregator,
                                    TypeSpecificAttentionAggregator)
from hgnn.models.tahan.neighborhood import MetaPathTransform

EDGES = torch.tensor([[0, 0, 1, 2, 2, 2, 4], [1, 3, 0, 6, 5, 1, 2]])


def test_type_specific_matches_equations():
    torch.manual_seed(0)
    ht, hn = torch.randn(5, 2, 3), torch.randn(7, 2, 3)
    layer = TypeSpecificAttentionAggregator(6, heads=2, dropout=0.0).eval()
    out, alpha = layer(ht, hn, EDGES, return_attention=True)
    e = F.leaky_relu((ht * layer.att_dst).sum(-1)[EDGES[0]]
                     + (hn * layer.att_src).sum(-1)[EDGES[1]], 0.2)
    a = softmax(e, EDGES[0], num_nodes=5)
    ref = torch.zeros(5, 2, 3).index_add_(0, EDGES[0], hn[EDGES[1]] * a.unsqueeze(-1))
    assert torch.allclose(alpha, a)
    assert torch.allclose(out, F.relu(ref).reshape(5, 6), atol=1e-6)
    assert torch.equal(out[3], torch.zeros(6))


def test_uniform_variant():
    torch.manual_seed(0)
    ht, hn = torch.randn(5, 2, 3), torch.randn(7, 2, 3)
    out = TypeSpecificAttentionAggregator(6, heads=2, uniform=True)(ht, hn, EDGES)
    deg = torch.bincount(EDGES[0], minlength=5).clamp(min=1).float()
    ref = torch.zeros(5, 2, 3).index_add_(0, EDGES[0], hn[EDGES[1]] / deg[EDGES[0]].view(-1, 1, 1))
    assert torch.allclose(out, F.relu(ref).reshape(5, 6), atol=1e-6)


@pytest.mark.parametrize('readout', ['q', 'scalar'])
def test_type_aware_per_node_softmax(readout):
    torch.manual_seed(0)
    agg = TypeAwareAttentionAggregator(4, 6, ['a', 'b', 'c'], readout=readout)
    h = {t: torch.randn(10, 6) for t in 'abc'}
    z, beta = agg(torch.randn(10, 4), h)
    assert z.shape == (10, 6) and beta.shape == (10, 3)
    assert torch.allclose(beta.sum(1), torch.ones(10))
    assert beta.std(0).sum() > 0
    ref = sum(beta[:, i:i + 1] * h[t] for i, t in enumerate('abc'))
    assert torch.allclose(z, ref, atol=1e-6)
    if readout == 'scalar':
        assert agg.fusion_channels == 1 and agg.q is None


def test_mean_fusion_variant():
    agg = TypeAwareAttentionAggregator(4, 6, ['a', 'b'], mean_only=True)
    h = {'a': torch.ones(3, 6), 'b': torch.zeros(3, 6)}
    z, beta = agg(torch.randn(3, 4), h)
    assert torch.allclose(beta, torch.full((3, 2), 0.5))
    assert torch.allclose(z, torch.full((3, 6), 0.5))


def _conv(**kw):
    return TAHANConv({'author': 5, 'paper': 7}, 8, 'author', ['paper', 'author'], heads=2, **kw)


def _inputs():
    torch.manual_seed(1)
    x_t = torch.randn(4, 5)
    x_n = {'author': torch.randn(4, 5), 'paper': torch.randn(6, 7)}
    ei = {'author': torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]),
          'paper': torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 5]])}
    return x_t, x_n, ei


def test_conv_normalisation_and_variant3():
    x_t, x_n, ei = _inputs()
    z = _conv().eval()(x_t, x_n, ei)
    assert torch.allclose(z.norm(dim=-1), torch.ones(4), atol=1e-5)
    z3 = _conv(normalize=False).eval()(x_t, x_n, ei)
    assert not torch.allclose(z3.norm(dim=-1), torch.ones(4))
    z, att = _conv().eval()(x_t, x_n, ei, return_attention=True)
    assert set(att['alpha']) == {'author', 'paper'} and att['beta'].shape == (4, 2)


def test_conv_projection_has_no_bias():
    assert all(lin.bias is None for lin in _conv().type_proj.values())


def test_model_gradients_and_parameter_groups():
    ds = synthetic_node_classification()
    nb = MetaPathTransform(['author-paper-author', 'author-paper-conference-paper-author'],
                           10, seed=0).neighborhoods(ds.graph)['author']
    model = TAHAN(ds.num_nodes, ds.features, 'author', nb.neighbor_types, ds.num_classes,
                  hidden_channels=16, heads=4)
    ids = ds.labeled_index[:32].numpy()
    loss = F.cross_entropy(model(nb.batch(ids)), ds.labels[ids])
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, no_grad
    groups = model.parameter_groups(0.001, 0.0)
    fusion = {id(p) for p in model.fusion_parameters()}
    assert groups[1]['weight_decay'] == 0.0 and groups[1]['name'] == 'type_aware_fusion'
    assert {id(p) for p in groups[1]['params']} == fusion
    assert not fusion & {id(p) for p in groups[0]['params']}
    assert 'conference' in model.inputs.embeddings
    linear = [m for m in model.classifier if isinstance(m, torch.nn.Linear)]
    assert [m.out_features for m in linear] == [128, 128, ds.num_classes]


def test_heads_must_divide_width():
    with pytest.raises(ValueError):
        TypeSpecificAttentionAggregator(10, heads=4)
