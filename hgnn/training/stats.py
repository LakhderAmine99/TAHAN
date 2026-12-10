from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def welch(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = stats.ttest_ind(a, b, equal_var=False)
    return {'t': float(res.statistic), 'p': float(res.pvalue),
            'mean_a': float(a.mean()), 'mean_b': float(b.mean()),
            'diff': float(a.mean() - b.mean())}


def holm(pvalues: Sequence[float]) -> List[float]:
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def compare(runs_a: Dict[str, Sequence[float]], runs_b: Dict[str, Sequence[float]],
            metrics: Sequence[str]) -> Dict[str, dict]:
    tests = {m: welch(runs_a[m], runs_b[m]) for m in metrics}
    adj = holm([tests[m]['p'] for m in metrics])
    for m, pa in zip(metrics, adj):
        tests[m]['p_holm'] = pa
    return tests
