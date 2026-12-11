"""Feature-similarity and personalized PageRank views of target nodes."""
import numpy as np
import scipy.sparse as sp

from hgnn.models.common import row_normalize
from hgnn.models.walks import walk_graph


def _similarity_features(ctx, flat, adjacency):
    root = ctx.target_type
    x = ctx.features.get(root)
    if x is None:
        rng = np.random.default_rng(ctx.seed)
        x = rng.standard_normal((flat.sizes[root], ctx.params['featureless_dim']), dtype=np.float32)
    else:
        x = x.numpy().astype(np.float32, copy=False)
    all_x = np.zeros((flat.num_nodes, x.shape[1]), dtype=np.float32)
    known = np.zeros(flat.num_nodes, dtype=bool)
    start = flat.offsets[root]
    known[start:start + len(x)] = True
    all_x[known] = x
    # Fill the first and second shells from target attributes. Other raw
    # attributes remain available to the actual message-passing model.
    for _ in range(2):
        counts = adjacency @ known.astype(np.float32)
        rows = np.flatnonzero(~known & (counts > 0))
        all_x[rows] = (adjacency[rows] @ all_x) / counts[rows, None]
        known[rows] = True
    norms = np.linalg.norm(all_x, axis=1, keepdims=True)
    return all_x / np.maximum(norms, 1e-12)


def _top(matrix, k):
    k = min(k, matrix.shape[1])
    cols = np.argpartition(-matrix, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(matrix, cols, axis=1)
    rows = np.repeat(np.arange(len(matrix)), k)
    out = sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=matrix.shape)
    out.eliminate_zeros()
    return out


def auxiliary_views(ctx, flat):
    p, root = ctx.params, ctx.target_type
    k, block, restart = p['neighbors'], p['view_block'], p['restart']
    if min(k, block, p['ppr_steps']) < 1 or not 0 < restart <= 1:
        raise ValueError('invalid top-k, block size or PageRank parameters')
    adjacency = walk_graph(ctx.graph, flat, ctx.edge_types)
    x = _similarity_features(ctx, flat, adjacency)
    deg = np.asarray(adjacency.sum(1)).ravel().clip(min=1)
    inv = sp.diags(deg ** -0.5)
    transition = (inv @ adjacency @ inv).tocsr()
    feature_rows, ppr_rows = [], {t: [] for t in flat.order}
    targets = flat.offsets[root] + np.arange(flat.sizes[root])
    for i in range(0, len(targets), block):
        ids = targets[i:i + block]
        sim = _top(np.exp(x[ids] @ x.T), k)
        feature_rows.append(row_normalize(sim))
        source = np.zeros((flat.num_nodes, len(ids)), dtype=np.float32)
        source[ids, np.arange(len(ids))] = 1
        rank = source
        for _ in range(p['ppr_steps']):
            updated = restart * source + (1 - restart) * (transition @ rank)
            diff = np.abs(updated - rank).max()
            rank = updated
            if diff < p['ppr_tol']:
                break
        for t in flat.order:
            start = flat.offsets[t]
            ppr_rows[t].append(_top(rank[start:start + flat.sizes[t]].T, k))
    feature = sp.vstack(feature_rows, format='csr')
    sim_views = {t: feature[:, flat.offsets[t]:flat.offsets[t] + flat.sizes[t]] for t in flat.order}
    ppr_views = {t: row_normalize(sp.vstack(rows, format='csr')) for t, rows in ppr_rows.items()}
    return sim_views, ppr_views
