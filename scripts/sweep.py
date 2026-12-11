import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pylint: disable=wrong-import-position
from hgnn.config import load_config
from main import TrainRunner

FIGURES = {
    6: ('model.hidden_channels', [64, 128, 256, 512, 1024]),
    7: ('model.heads', [2, 4, 6, 8, 12]),
    11: ('neighborhood.k_max', [25, 50, 100, 150, 200, 300]),
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Hyperparameter sweeps for Figs. 6, 7 and 11.')
    p.add_argument('--config', required=True)
    p.add_argument('--figure', type=int, choices=sorted(FIGURES))
    p.add_argument('--param')
    p.add_argument('--values', nargs='*')
    p.add_argument('--set', nargs='*', default=[])
    p.add_argument('--data-root', default=None)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--output', default=None, help='CSV path')
    args = p.parse_args(argv)

    if args.figure:
        param, values = FIGURES[args.figure]
    elif args.param and args.values:
        param, values = args.param, [yaml.safe_load(v) for v in args.values]
    else:
        p.error('give --figure or --param with --values')
    base = list(args.set) + ([f'data_root={args.data_root}'] if args.data_root else [])

    rows = []
    for value in values:
        cfg = load_config(args.config, base + [f'{param}={value}'])
        m = cfg['model']
        if m['hidden_channels'] % m['heads']:
            print(f'{param}={value}: skipped, hidden_channels {m["hidden_channels"]} '
                  f'is not divisible by heads {m["heads"]}')
            continue
        print(f'=== {param}={value}', flush=True)
        runner = TrainRunner(cfg, dry_run=args.dry_run)
        results = runner.train()
        if args.dry_run:
            continue
        row = {'param': param, 'value': value, 'runs': len(results)}
        pairs = [r['neighborhood'].get('total_sampled_pairs') for r in results
                 if isinstance(r.get('neighborhood'), dict)]
        row['retained_pairs'] = float(np.mean(pairs)) if pairs and None not in pairs else ''
        times = [r['epoch_seconds'] for r in results if r.get('epoch_seconds')]
        row['epoch_seconds'] = float(np.mean(times)) if times else ''
        for metric, s in runner.test().items():
            row[f'{metric}_mean'], row[f'{metric}_std'] = s['mean'], s['std']
            validation_scores = [r['val'][metric] for r in results if metric in r['val']]
            if validation_scores:
                row[f'val_{metric}_mean'] = float(np.mean(validation_scores))
        rows.append(row)

    if rows:
        out = args.output or os.path.join(
            'runs', 'sweeps', f'{cfg["dataset"]}_{param.split(".")[-1]}.csv')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('param', 'value'), k))
        with open(out, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
