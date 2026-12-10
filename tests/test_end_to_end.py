import json

import pytest

import main as entry
from scripts import preprocessing_time, significance, sweep


@pytest.mark.parametrize('config', ['configs/synthetic.yaml', 'configs/synthetic_lp.yaml'])
def test_dry_run(config):
    assert entry.main(['--config', config, '--dry-run']) == 0


@pytest.mark.parametrize('config', ['configs/synthetic.yaml', 'configs/synthetic_lp.yaml'])
def test_short_run_writes_results(config, tmp_path):
    out = tmp_path / 'res.json'
    assert entry.main(['--config', config, '--set', 'optim.epochs=2', 'runs=2',
                       '--output', str(out)]) == 0
    res = json.loads(out.read_text())
    assert len(res['runs']) == 2 and res['summary']


@pytest.mark.parametrize('variant', [1, 2, 3])
def test_ablation_variants_run(variant):
    assert entry.main(['--config', 'configs/synthetic.yaml', '--dry-run',
                       '--set', f'model.variant={variant}']) == 0


def test_aminer_large_code_path(tmp_path):
    out = tmp_path / 'res.json'
    assert entry.main(['--config', 'configs/synthetic.yaml', '--set', 'optim.epochs=2',
                       'runs=1', 'optim.batch_size=16', 'optim.eval_batch_size=7',
                       'neighborhood.target_rows=labeled',
                       'neighborhood.sample_intermediate=true',
                       'neighborhood.block_size=13', '--output', str(out)]) == 0
    run = json.loads(out.read_text())['runs'][0]
    assert run['neighborhood']['sample_intermediate']
    assert run['neighborhood']['num_target_rows'] == sum(run['split_sizes'].values())


def test_han_baseline_runs():
    assert entry.main(['--config', 'configs/synthetic.yaml', '--dry-run',
                       '--model', 'han', '--set', 'baseline.model.hidden=4']) == 0


def test_scripts(tmp_path):
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    for path, seed in ((a, 0), (b, 10)):
        entry.main(['--config', 'configs/synthetic.yaml', '--set', 'optim.epochs=2',
                    'runs=3', f'seed={seed}', '--output', str(path)])
    assert significance.main([str(a), str(b)]) == 0
    assert significance.main([str(a), '--baseline', 'macro_f1=50,1,10',
                              'micro_f1=50,1,10']) == 0
    assert preprocessing_time.main(['synthetic', '--k-max', '5', '10']) == 0
    assert sweep.main(['--config', 'configs/synthetic.yaml', '--param',
                       'model.heads', '--values', '2', '3', '4', '--dry-run']) == 0
