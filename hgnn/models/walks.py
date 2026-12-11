"""Seeded random-walk contexts for HetGNN and GATNE."""
import numpy as np
import scipy.sparse as sp
import torch


def walk_graph(graph, flat, relations):
    rows, cols = [], []
    for s, r, t in relations:
        src, dst = graph[s, r, t].edge_index.numpy()
        rows.append(src + flat.offsets[s])
        cols.append(dst + flat.offsets[t])
    row, col = np.concatenate(rows), np.concatenate(cols)
    adj = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)),
                        shape=(flat.num_nodes, flat.num_nodes))
    return adj.maximum(adj.T).sign().tocsr()


def walk_step(adj, nodes, rng):
    start = adj.indptr[nodes]
    degree = adj.indptr[nodes + 1] - start
    active = degree > 0
    result = nodes.copy()
    offsets = (rng.random(active.sum()) * degree[active]).astype(np.int64)
    result[active] = adj.indices[start[active] + offsets]
    return result


def walk_pairs(adj, p, rng):
    length, window, size = p['walk_length'], p['window'], p['pair_batch']
    if length < 2 or min(window, size, p['walks_per_node']) < 1:
        raise ValueError('walks need at least two nodes and positive sampling sizes')
    starts = np.flatnonzero(np.diff(adj.indptr))
    for _ in range(p['walks_per_node']):
        shuffled = rng.permutation(starts)
        for start in range(0, len(shuffled), 128):
            roots = shuffled[start:start + 128]
            steps = [roots]
            for _ in range(length - 1):
                steps.append(walk_step(adj, steps[-1], rng))
            walks = np.stack(steps, axis=1)
            left, right = [], []
            for distance in range(1, min(window + 1, length)):
                left.append(walks[:, :-distance].ravel())
                right.append(walks[:, distance:].ravel())
            a, b = np.concatenate(left), np.concatenate(right)
            center, context = np.concatenate((a, b)), np.concatenate((b, a))
            order = rng.permutation(len(center))
            for offset in range(0, len(order), size):
                ids = order[offset:offset + size]
                yield center[ids], context[ids]


def typed_negatives(context, boundaries, count):
    """Uniform noise over the context type, excluding the positive ID."""
    kind = torch.bucketize(context, boundaries[1:-1], right=True)
    start = boundaries[kind, None]
    size = (boundaries[kind + 1, None] - start)
    choice = (torch.rand((len(context), count), device=context.device) * (size - 1)).long() + start
    other = choice + (choice >= context[:, None]).long()
    return torch.where(size > 1, other, start), size > 1
