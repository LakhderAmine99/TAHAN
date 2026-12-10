from typing import Dict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, f1_score,
                             normalized_mutual_info_score, roc_auc_score)


def classification_scores(y_true, y_pred) -> Dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        'macro_f1': 100.0 * f1_score(y_true, y_pred, average='macro'),
        'micro_f1': 100.0 * f1_score(y_true, y_pred, average='micro'),
    }


def clustering_scores(embeddings, y_true, n_clusters: int, seed: int = 0,
                      n_init: int = 10) -> Dict[str, float]:
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed)
    pred = km.fit_predict(np.asarray(embeddings, dtype=np.float64))
    return {
        'nmi': 100.0 * normalized_mutual_info_score(y_true, pred),
        'ari': 100.0 * adjusted_rand_score(y_true, pred),
        'kmeans_objective': float(km.inertia_),
    }


def roc_auc(labels, scores) -> float:
    return 100.0 * roc_auc_score(np.asarray(labels), np.asarray(scores))


def hgb_mrr(src, scores, labels) -> float:
    src, scores, labels = (np.asarray(src), np.asarray(scores, dtype=np.float64),
                           np.asarray(labels))
    if src.size == 0:
        return 0.0
    order = np.lexsort((-scores, src))
    src_s, lab_s = src[order], labels[order]
    starts = np.flatnonzero(np.r_[True, src_s[1:] != src_s[:-1]])
    group = np.cumsum(np.r_[True, src_s[1:] != src_s[:-1]]) - 1
    rank = np.arange(src_s.size) - starts[group]
    best = np.full(starts.size, np.inf)
    pos = lab_s == 1
    np.minimum.at(best, group[pos], rank[pos])
    best = best[np.isfinite(best)]
    return 100.0 * float(np.mean(1.0 / (1.0 + best))) if best.size else 0.0
