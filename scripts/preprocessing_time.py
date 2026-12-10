import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pylint: disable=wrong-import-position
from hgnn.config import load_config
from hgnn.datasets import NodeClassificationDataset, load_dataset
from hgnn.models.tahan.neighborhood import MetaPathTransform
from hgnn.utils import save_json

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')
DATASETS = ['dblp', 'imdb', 'acm', 'aminer', 'aminer_large', 'pubmed', 'lastfm']

PAPER_PAIRS = {
    'dblp': {25: 211310, 300: 2439527},
    'acm': {25: 92658, 300: 869585},
    'imdb': {150: 113970, 300: 113970},
    'aminer': {150: 218239, 300: 218514},
}


def time_dataset(name: str, root: str, k_max: int, repeats: int, seed: int) -> dict:
    cfg = load_config(os.path.join(CONFIG_DIR, f'{name}.yaml'), [f'neighborhood.k_max={k_max}'])
    ds = load_dataset(name, root)
    nb = cfg['neighborhood']
    groups = nb['metapaths'] if isinstance(nb['metapaths'], dict) else {None: nb['metapaths']}
    target_index = None
    if isinstance(ds, NodeClassificationDataset) and nb['target_rows'] == 'labeled':
        target_index = ds.labeled_index.numpy()
    times, pairs = [], 0
    for r in range(repeats):
        t0 = time.perf_counter()
        pairs = 0
        for mps in groups.values():
            tr = MetaPathTransform(mps, k_max, target_index=target_index,
                                   sample_intermediate=nb['sample_intermediate'],
                                   step_budget=nb['step_budget'],
                                   block_size=nb['block_size'], seed=seed + r,
                                   with_direct_neighbors=nb['with_direct_neighbors'])
            tr.neighborhoods(ds.graph)
            pairs += tr.stats['total_sampled_pairs']
        times.append(time.perf_counter() - t0)
    return {'dataset': name, 'k_max': k_max, 'seconds_mean': float(np.mean(times)),
            'seconds_std': float(np.std(times)), 'repeats': repeats,
            'retained_pairs': pairs,
            'paper_pairs': PAPER_PAIRS.get(name, {}).get(k_max)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Time the neighborhood construction (Fig. 9).')
    p.add_argument('datasets', nargs='*', default=DATASETS)
    p.add_argument('--root', default='data')
    p.add_argument('--k-max', nargs='*', type=int, default=[300])
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', default=None)
    args = p.parse_args(argv)

    rows = []
    for name in args.datasets:
        for k in args.k_max:
            res = time_dataset(name, args.root, k, args.repeats, args.seed)
            rows.append(res)
            ref = f'  (Sec. 7.2: {res["paper_pairs"]:,})' if res['paper_pairs'] else ''
            print(f'{name:13s} K_max={k:4d}  {res["seconds_mean"]:9.2f}s  '
                  f'pairs {res["retained_pairs"]:,}{ref}', flush=True)
    if args.output:
        save_json(rows, args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
