import numpy as np
import pytest

from hgnn.config import load_config
from hgnn.training.link_prediction import sample_negatives, two_hop_candidates
from hgnn.training.metrics import clustering_scores, hgb_mrr
from hgnn.training.stats import holm


def test_hgb_mrr():
    src = [0, 0, 0, 1, 1]
    score = [0.9, 0.5, 0.1, 0.3, 0.2]
    label = [0, 1, 1, 1, 0]
    assert hgb_mrr(src, score, label) == pytest.approx(100 * (0.5 + 1.0) / 2)
    assert hgb_mrr([0, 1], [0.1, 0.2], [1, 0]) == pytest.approx(100.0)


def test_holm():
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])


def test_clustering_perfect_split():
    emb = np.vstack([np.random.default_rng(0).normal(0, 0.01, (20, 2)) + c
                     for c in ([0, 0], [5, 5])])
    y = np.repeat([0, 1], 20)
    res = clustering_scores(emb, y, 2)
    assert res['nmi'] == pytest.approx(100.0) and res['ari'] == pytest.approx(100.0)


def test_two_hop_negatives():
    import torch
    pos = torch.tensor([[0, 1, 1], [0, 0, 1]])
    cand = two_hop_candidates(pos, 2, 3, symmetric=False)
    assert cand[0].indices.tolist() == [1]
    keys = np.array([0 * 3 + 0, 1 * 3 + 0, 1 * 3 + 1])
    neg = sample_negatives(np.array([0, 0, 0]), cand, 3, keys, np.random.default_rng(0))
    assert neg.tolist() == [1, 1, 1]


def test_config_overrides_and_variants():
    cfg = load_config('configs/dblp.yaml', ['model.heads=4', 'split=[0.6,0.2,0.2]'])
    assert cfg['model']['heads'] == 4 and cfg['split'] == [0.6, 0.2, 0.2]
    assert cfg['model']['hidden_channels'] == 256
    assert load_config('configs/dblp.yaml', ['model.variant=1'])['model']['uniform_type_specific']
    assert load_config('configs/dblp.yaml', ['model.variant=2'])['model']['mean_type_aware']
    assert not load_config('configs/dblp.yaml', ['model.variant=3'])['model']['normalize']
    with pytest.raises(KeyError):
        load_config('configs/dblp.yaml', ['model.hiden_channels=3'])


@pytest.mark.parametrize('name', ['dblp', 'imdb', 'acm', 'aminer', 'aminer_large',
                                  'pubmed', 'lastfm', 'synthetic', 'synthetic_lp'])
def test_all_configs_load(name):
    cfg = load_config(f'configs/{name}.yaml')
    assert cfg['model']['hidden_channels'] % cfg['model']['heads'] == 0
    assert cfg['neighborhood']['metapaths']
