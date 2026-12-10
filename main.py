import argparse
import os
import sys
import time
from typing import List, Optional

import numpy as np

from hgnn.config import dump_config, load_config
from hgnn.datasets import load_dataset
from hgnn.models.registry import is_baseline
from hgnn.models.tahan.train import TASKS
from hgnn.training.baselines import TASKS as BASELINE_TASKS
from hgnn.utils import resolve_device, save_json

SUMMARY_METRICS = {
    'node_classification': ['macro_f1', 'micro_f1', 'nmi', 'ari'],
    'link_prediction': ['roc_auc', 'mrr'],
}


class TrainRunner():
    def __init__(self, config: dict, dry_run: bool = False,
                 seeds: Optional[List[int]] = None, quiet: bool = False) -> None:
        self.cfg = config
        self.dry_run = dry_run
        self.device = resolve_device(config['device'])
        self.seeds = (list(seeds) if seeds is not None else
                      [config['seed'] + r for r in range(config['runs'])])
        if dry_run and seeds is None:
            self.seeds = self.seeds[:1]
        self.quiet = quiet
        self.dataset = None
        self.results: List[dict] = []

    def log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, flush=True)

    def prepare(self):
        if self.dataset is None:
            t0 = time.perf_counter()
            self.dataset = load_dataset(self.cfg['dataset'], self.cfg['data_root'])
            self.log(f'loaded {self.cfg["dataset"]} in {time.perf_counter() - t0:.1f}s: '
                     f'{self.dataset.summary()["num_nodes"]}')
            task = self.cfg['task']
            kind = type(self.dataset).__name__
            expected = {'node_classification': 'NodeClassificationDataset',
                        'link_prediction': 'LinkPredictionDataset'}[task]
            if kind != expected:
                raise ValueError(f'task {task!r} needs a {expected}, '
                                 f'dataset {self.cfg["dataset"]!r} is a {kind}')
        return self.dataset

    def train(self) -> List[dict]:
        self.prepare()
        tasks = BASELINE_TASKS if is_baseline(self.cfg['model']['name']) else TASKS
        run = tasks[self.cfg['task']]
        self.results = []
        for i, seed in enumerate(self.seeds):
            self.log(f'run {i + 1}/{len(self.seeds)} (seed {seed}) on {self.device}')
            self.results.append(run(self.cfg, self.dataset, seed, self.device,
                                    dry_run=self.dry_run, log=self.log))
        return self.results

    def test(self) -> dict:
        summary = {}
        for metric in SUMMARY_METRICS[self.cfg['task']]:
            values = [r[metric] for r in self.results if metric in r]
            if values:
                summary[metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    'runs': values,
                }
        return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train and evaluate TAHAN or a baseline from a config file.')
    p.add_argument('--config', required=True, help='YAML file in configs/')
    p.add_argument('--model', default=None,
                   help='tahan (default) or a baseline from hgnn/models/, e.g. hgt')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                   help='override config values, e.g. model.heads=4')
    p.add_argument('--seeds', nargs='*', type=int, default=None,
                   help='explicit run seeds (default: seed .. seed+runs-1)')
    p.add_argument('--data-root', default=None, help='overrides data_root')
    p.add_argument('--device', default=None, help='auto | cpu | cuda | cuda:1')
    p.add_argument('--dry-run', action='store_true',
                   help='load data, build neighborhoods and the model, run one '
                        'forward/backward pass; no training, nothing saved')
    p.add_argument('--output', default=None, help='results JSON path')
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = list(args.set)
    if args.model:
        overrides.insert(0, f'model.name={args.model}')
    if args.data_root:
        overrides.append(f'data_root={args.data_root}')
    if args.device:
        overrides.append(f'device={args.device}')
    cfg = load_config(args.config, overrides)

    runner = TrainRunner(cfg, dry_run=args.dry_run, seeds=args.seeds)
    runner.train()
    if args.dry_run:
        print(f'dry run finished for {cfg["dataset"]} ({cfg["task"]}, model '
              f'{cfg["model"]["name"]})')
        return 0

    summary = runner.test()
    for metric, s in summary.items():
        print(f'{metric:10s} {s["mean"]:.2f} +/- {s["std"]:.2f}  over {len(s["runs"])} runs')
    stamp = time.strftime('%Y%m%d-%H%M%S')
    out = args.output or os.path.join(cfg['output_dir'], cfg['dataset'],
                                      f'{cfg["model"]["name"]}-{stamp}.json')
    save_json({'config': cfg, 'summary': summary, 'runs': runner.results}, out)
    with open(os.path.splitext(out)[0] + '.yaml', 'w', encoding='utf-8') as fh:
        fh.write(dump_config(cfg))
    print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
