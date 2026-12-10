import argparse
import os
import sys

from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pylint: disable=wrong-import-position
from hgnn.training.stats import compare, holm
from hgnn.utils import load_json


def _runs(path: str) -> dict:
    data = load_json(path)
    return {m: s['runs'] for m, s in data['summary'].items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Welch t-tests with Holm correction.')
    p.add_argument('ours')
    p.add_argument('other', nargs='?')
    p.add_argument('--baseline', nargs='*', default=[], metavar='METRIC=MEAN,STD,N')
    p.add_argument('--metrics', nargs='*', default=None)
    args = p.parse_args(argv)

    ours = _runs(args.ours)
    if args.other:
        other = _runs(args.other)
        metrics = args.metrics or [m for m in ours if m in other]
        res = compare(ours, other, metrics)
        for m in metrics:
            r = res[m]
            print(f'{m:10s} {r["mean_a"]:.2f} vs {r["mean_b"]:.2f}  diff {r["diff"]:+.2f}  '
                  f'p {r["p"]:.4g}  p_holm {r["p_holm"]:.4g}')
        return 0

    if not args.baseline:
        p.error('give a second result file or --baseline')
    rows = []
    for item in args.baseline:
        metric, vals = item.split('=')
        mean, std, n = (float(v) for v in vals.split(','))
        a = ours[metric]
        test = stats.ttest_ind_from_stats(
            float(sum(a) / len(a)), float(stats.tstd(a)) if len(a) > 1 else 0.0, len(a),
            mean, std, int(n), equal_var=False)
        rows.append((metric, sum(a) / len(a), mean, float(test.pvalue)))
    for (metric, ma, mb, pv), pa in zip(rows, holm([r[3] for r in rows])):
        print(f'{metric:10s} {ma:.2f} vs {mb:.2f}  diff {ma - mb:+.2f}  p {pv:.4g}  p_holm {pa:.4g}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
