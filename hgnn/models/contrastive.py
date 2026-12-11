"""Metapath views and the multi-positive objective used by HeCo and GTC."""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hgnn.models.common import metapath_matrix, scipy_to_torch, symmetric_metapaths


class SemanticAttention(nn.Module):
    def __init__(self, hidden, dropout=0.0):
        super().__init__()
        self.transform = nn.Linear(hidden, hidden)
        self.query = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.query, std=hidden ** -0.5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, views):
        stack = torch.stack(views, dim=1)
        scores = self.transform(stack).tanh().mean(0) @ self.dropout(self.query)
        return (stack * scores.softmax(0)[None, :, None]).sum(1)


def top_neighbors(matrix, count):
    """Keep the largest nonzero entries per row, breaking ties by column ID."""
    if count < 1:
        raise ValueError('neighbor count must be positive')
    mat = matrix.tocsr(copy=True)
    mat.sum_duplicates()
    for row, (start, stop) in enumerate(zip(mat.indptr[:-1], mat.indptr[1:])):
        if stop - start > count:
            columns = mat.indices[start:stop]
            order = np.lexsort((columns, columns != row, -mat.data[start:stop]))
            mat.data[start + order[count:]] = 0
    mat.eliminate_zeros()
    return mat


class MetapathViews(nn.Module):
    def __init__(self, ctx, positive_count=None, min_paths=None):
        super().__init__()
        paths = symmetric_metapaths(ctx, ctx.target_type)
        self.num_paths = len(paths)
        n = ctx.num_nodes[ctx.target_type]
        score = sp.csr_matrix((n, n), dtype=np.float32)
        for i, path in enumerate(paths):
            links = metapath_matrix(ctx.graph, path, binary=True)
            score = score + links
            links.setdiag(1)
            degree = np.asarray(links.sum(1)).ravel()
            inv = sp.diags(degree ** -0.5)
            self.register_buffer(f'adj_{i}', scipy_to_torch(inv @ links @ inv), persistent=False)
        if min_paths is None:
            score = top_neighbors(score, positive_count)
            empty = np.diff(score.indptr) == 0
            score = score + sp.diags(empty.astype(np.float32))
        else:
            if min_paths < 1:
                raise ValueError('min_paths must be positive')
            score.data[score.data < min_paths] = 0
            score.eliminate_zeros()
            score.setdiag(1)
        score.sort_indices()
        self.register_buffer('rowptr', torch.from_numpy(score.indptr.astype(np.int64)), persistent=False)
        self.register_buffer('columns', torch.from_numpy(score.indices.astype(np.int64)), persistent=False)

    def adj(self, i):
        return getattr(self, f'adj_{i}')


class CrossViewLoss(nn.Module):
    def __init__(self, hidden, temperature, weight, chunk_size):
        super().__init__()
        if temperature <= 0 or not 0 <= weight <= 1 or chunk_size < 1:
            raise ValueError('invalid cross-view temperature, weight, or chunk size')
        self.project = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.temperature, self.weight, self.chunk_size = temperature, weight, chunk_size

    def _direction(self, source, target, views):
        # Each anchor sees every target. Recompute score blocks during backward
        # so the full N by N similarity matrix is never retained.
        def block(anchors, candidates, ptr, cols):
            scores = anchors @ candidates.T / self.temperature
            rows = torch.arange(len(anchors), device=scores.device).repeat_interleave(ptr.diff())
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask[rows, cols] = True
            return (scores.logsumexp(1) - scores.masked_fill(~mask, -torch.inf).logsumexp(1)).sum()

        total = source.new_zeros(())
        for start in range(0, len(source), self.chunk_size):
            end = min(start + self.chunk_size, len(source))
            ptr = views.rowptr[start:end + 1]
            cols = views.columns[ptr[0]:ptr[-1]]
            total = total + checkpoint(block, source[start:end], target, ptr, cols,
                                       use_reentrant=False)
        return total / len(source)

    def forward(self, first, second, views):
        left, right = (F.normalize(self.project(x), dim=-1) for x in (first, second))
        return (self.weight * self._direction(left, right, views)
                + (1 - self.weight) * self._direction(right, left, views))
