import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hgnn.models.common import BaselineContext, BaselineModel, row_normalize
from hgnn.transforms.metapath import relation_matrix

TASKS = ('node_classification', 'link_prediction')


def xavier_uniform_(tensor: Tensor, gain: float = 1.0) -> Tensor:
    fan_in, fan_out = tensor.size()[-2:]
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    a = math.sqrt(3.0) * std
    with torch.no_grad():
        return tensor.uniform_(-a, a)


class Transformer(nn.Module):
    def __init__(self, n_channels: int, num_heads: int = 1, att_drop: float = 0.0,
                 act: str = 'none') -> None:
        super().__init__()
        assert n_channels % (num_heads * 4) == 0
        self.num_heads = num_heads
        self.query = nn.Linear(n_channels, n_channels // 4)
        self.key = nn.Linear(n_channels, n_channels // 4)
        self.value = nn.Linear(n_channels, n_channels)
        self.gamma = nn.Parameter(torch.tensor([0.0]))
        self.att_drop = nn.Dropout(att_drop)
        self.act = {'sigmoid': torch.sigmoid, 'relu': F.relu,
                    'leaky_relu': lambda x: F.leaky_relu(x, 0.2),
                    'none': lambda x: x}[act]

    def forward(self, x: Tensor) -> Tensor:
        b, m, c = x.size()
        h = self.num_heads
        f = self.query(x).view(b, m, h, -1).permute(0, 2, 1, 3)
        g = self.key(x).view(b, m, h, -1).permute(0, 2, 3, 1)
        v = self.value(x).view(b, m, h, -1).permute(0, 2, 1, 3)
        beta = self.att_drop(F.softmax(self.act(f @ g / math.sqrt(f.size(-1))), dim=-1))
        o = self.gamma * (beta @ v)
        return o.permute(0, 2, 1, 3).reshape(b, m, c) + x


class LinearPerMetapath(nn.Module):
    def __init__(self, cin: int, cout: int, num_metapaths: int) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_metapaths, cin, cout))
        self.bias = nn.Parameter(torch.zeros(num_metapaths, cout))
        xavier_uniform_(self.W, gain=nn.init.calculate_gain('relu'))

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum('bcm,cmn->bcn', x, self.W) + self.bias.unsqueeze(0)


def type_adjacency(ctx: BaselineContext) -> Dict[Tuple[str, str], sp.csr_matrix]:
    pairs = {(s, d) for s, _, d in ctx.edge_types}
    return {(a, b): row_normalize(relation_matrix(ctx.graph, (a, b)))
            for a, b in sorted(pairs)}


def propagate_paths(adj: Dict[Tuple[str, str], sp.csr_matrix], root: str, rows: np.ndarray,
                    num_hops: int, n_root: int) -> Dict[Tuple[str, ...], sp.csr_matrix]:
    start = sp.csr_matrix((np.ones(len(rows), dtype=np.float32),
                           (np.arange(len(rows)), rows)), shape=(len(rows), n_root))
    out = {(root,): start}
    frontier = {(root,): start}
    for _ in range(num_hops):
        nxt = {}
        for path, mat in frontier.items():
            for (a, b), rel in adj.items():
                if a == path[-1]:
                    nxt[path + (b,)] = (mat @ rel).tocsr()
        out.update(nxt)
        frontier = nxt
    return out


def label_paths(adj: Dict[Tuple[str, str], sp.csr_matrix], root: str, rows: np.ndarray,
                num_hops: int, n_root: int) -> Dict[Tuple[str, ...], sp.csr_matrix]:
    paths = propagate_paths(adj, root, rows, num_hops, n_root)
    out = {}
    for path, mat in paths.items():
        if len(path) > 1 and path[-1] == root:
            mat = mat.tocoo()
            keep = mat.col != rows[mat.row]
            out[path] = sp.csr_matrix((mat.data[keep], (mat.row[keep], mat.col[keep])),
                                      shape=mat.shape)
    return out


def _sparse(mat: sp.csr_matrix) -> Tensor:
    coo = mat.tocoo()
    index = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    return torch.sparse_coo_tensor(index, torch.from_numpy(coo.data.astype(np.float32)),
                                   coo.shape).coalesce()


class PathInputs(nn.Module):
    def __init__(self, ctx: BaselineContext, root: str, rows: np.ndarray, num_hops: int,
                 embed_size: int, adj) -> None:
        super().__init__()
        paths = propagate_paths(adj, root, rows, num_hops, ctx.num_nodes[root])
        self.keys: List[str] = []
        self.dense: Dict[str, bool] = {}
        self.embeding = nn.ParameterDict()
        for path, mat in paths.items():
            key = '-'.join(path)
            src = path[-1]
            x = ctx.features.get(src)
            if x is not None:
                feat = torch.from_numpy((mat @ x.numpy().astype(np.float32)).astype(np.float32))
                self.register_buffer(f'f_{len(self.keys)}', feat, persistent=False)
                self.embeding[key] = nn.Parameter(torch.empty(feat.size(1), embed_size))
                self.dense[key] = True
            else:
                self._sparse_rows(len(self.keys), mat)
                self.embeding[key] = nn.Parameter(torch.empty(mat.shape[1], embed_size))
                self.dense[key] = False
            self.keys.append(key)
        for p in self.embeding.values():
            nn.init.uniform_(p, -0.5, 0.5)

    def _sparse_rows(self, i: int, mat: sp.csr_matrix) -> None:
        mat = mat.tocsr()
        self.register_buffer(f'p_{i}', torch.from_numpy(mat.indptr.astype(np.int64)),
                             persistent=False)
        self.register_buffer(f'c_{i}', torch.from_numpy(mat.indices.astype(np.int64)),
                             persistent=False)
        self.register_buffer(f'v_{i}', torch.from_numpy(mat.data.astype(np.float32)),
                             persistent=False)

    def _gather(self, i: int, rows: Tensor, weight: Tensor) -> Tensor:
        ptr, col, val = getattr(self, f'p_{i}'), getattr(self, f'c_{i}'), getattr(self, f'v_{i}')
        start, end = ptr[rows], ptr[rows + 1]
        counts = end - start
        owner = torch.repeat_interleave(torch.arange(rows.numel(), device=rows.device), counts)
        offs = torch.arange(int(counts.sum()), device=rows.device) - \
            torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        pos = torch.repeat_interleave(start, counts) + offs
        out = torch.zeros(rows.numel(), weight.size(1), device=weight.device, dtype=weight.dtype)
        return out.index_add_(0, owner, weight[col[pos]] * val[pos].unsqueeze(-1))

    def forward(self, rows: Tensor) -> Dict[str, Tensor]:
        out = {}
        for i, key in enumerate(self.keys):
            w = self.embeding[key]
            if self.dense[key]:
                out[key] = getattr(self, f'f_{i}')[rows] @ w
            else:
                out[key] = self._gather(i, rows, w)
        return out


def _task_mlp(hidden: int, nclass: int, layers: int, dropout: float) -> nn.Sequential:
    mods: List[nn.Module] = [nn.PReLU(), nn.Dropout(dropout)]
    for _ in range(layers - 1):
        mods += [nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden, affine=False),
                 nn.PReLU(), nn.Dropout(dropout)]
    mods += [nn.Linear(hidden, nclass),
             nn.BatchNorm1d(nclass, affine=False, track_running_stats=False)]
    return nn.Sequential(*mods)


class _ResidualTaskMLP(nn.Module):
    def __init__(self, hidden: int, nclass: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.PReLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden, affine=False),
            nn.PReLU(), nn.Dropout(dropout)) for _ in range(layers - 1)])
        self.out = nn.Sequential(nn.Linear(hidden, nclass),
                                 nn.LayerNorm(nclass, elementwise_affine=False))

    def forward(self, x: Tensor) -> Tensor:
        x = self.head(x)
        for block in self.blocks:
            x = block(x) + x
        return self.out(x)


class SeHGNNEncoder(nn.Module):
    # pylint: disable=too-many-arguments
    def __init__(self, ctx: BaselineContext, root: str, rows: np.ndarray, adj,
                 label_onehot: Optional[np.ndarray]) -> None:
        super().__init__()
        p = ctx.params
        self.inputs = PathInputs(ctx, root, rows, p['num_hops'], p['embed_size'], adj)
        self.label_keys: List[str] = []
        self.labels_embeding = nn.ParameterDict()
        if label_onehot is not None:
            for path, mat in label_paths(adj, root, rows, p['num_label_hops'],
                                         ctx.num_nodes[root]).items():
                key = '-'.join(path)
                feat = torch.from_numpy((mat @ label_onehot).astype(np.float32))
                self.register_buffer(f'l_{len(self.label_keys)}', feat, persistent=False)
                self.labels_embeding[key] = nn.Parameter(
                    torch.empty(label_onehot.shape[1], p['embed_size']))
                self.label_keys.append(key)
            for w in self.labels_embeding.values():
                nn.init.uniform_(w, -0.5, 0.5)
        self.feat_keys = sorted(self.inputs.keys)
        self.label_keys_sorted = sorted(self.label_keys)
        channels = len(self.feat_keys) + len(self.label_keys)
        hidden, dropout = p['hidden'], p['dropout']
        mods: List[nn.Module] = [LinearPerMetapath(p['embed_size'], hidden, channels),
                                 nn.LayerNorm([channels, hidden]), nn.PReLU(),
                                 nn.Dropout(dropout)]
        for _ in range(p['n_fp_layers'] - 1):
            mods += [LinearPerMetapath(hidden, hidden, channels),
                     nn.LayerNorm([channels, hidden]), nn.PReLU(), nn.Dropout(dropout)]
        self.feature_projection = nn.Sequential(*mods)
        self.semantic_fusion = Transformer(hidden, num_heads=p['num_heads'],
                                           att_drop=p['att_drop'], act=p['act'])
        self.fc_after_concat = nn.Linear(channels * hidden, hidden)
        self.residual = p['residual']
        self.res_fc = nn.Linear(p['embed_size'], hidden) if self.residual else None
        self.input_drop = nn.Dropout(p['input_drop'])
        self.root_key = root

    def forward(self, rows: Tensor) -> Tensor:
        feats = {k: self.input_drop(v) for k, v in self.inputs(rows).items()}
        labels = {k: self.input_drop(getattr(self, f'l_{i}')[rows] @ self.labels_embeding[k])
                  for i, k in enumerate(self.label_keys)}
        x = [feats[k] for k in self.feat_keys] + [labels[k] for k in self.label_keys_sorted]
        x = torch.stack(x, dim=1)
        b = x.size(0)
        x = self.feature_projection(x)
        x = self.semantic_fusion(x).transpose(1, 2)
        x = self.fc_after_concat(x.reshape(b, -1))
        if self.res_fc is not None:
            x = x + self.res_fc(feats[self.root_key])
        return x


class SeHGNN(BaselineModel):
    def __init__(self, ctx: BaselineContext) -> None:
        super().__init__(ctx)
        p = ctx.params
        adj = type_adjacency(ctx)
        self.encoders = nn.ModuleDict()
        self.row_of: Dict[str, Optional[Tensor]] = {}
        for root in ctx.roots:
            n = ctx.num_nodes[root]
            rows = np.arange(n)
            if ctx.node_classification and p['labeled_rows_only']:
                rows = torch.nonzero(ctx.labels >= 0).view(-1).numpy()
            position = torch.full((n,), -1, dtype=torch.long)
            position[torch.from_numpy(rows)] = torch.arange(len(rows))
            self.register_buffer(f'pos_{root}', position, persistent=False)
            onehot = None
            if ctx.node_classification and p['label_feats']:
                onehot = np.zeros((n, ctx.num_classes), dtype=np.float32)
                tr = ctx.train_index.numpy()
                onehot[tr, ctx.labels[tr].numpy()] = 1.0
            self.encoders[root] = SeHGNNEncoder(ctx, root, rows, adj, onehot)
        if ctx.node_classification:
            make = _ResidualTaskMLP if p['task_residual'] else _task_mlp
            self.task_mlp = make(p['hidden'], ctx.num_classes, p['n_task_layers'],
                                 p['dropout'])

    def _rows(self, root: str, index: Optional[Tensor]) -> Tensor:
        pos = getattr(self, f'pos_{root}')
        if index is None:
            return pos[pos >= 0]
        return pos[index]

    def embed(self, index: Optional[Tensor] = None) -> Tensor:
        root = self.target_type
        return self.encoders[root](self._rows(root, index))

    def logits(self, index: Optional[Tensor] = None) -> Tensor:
        return self.task_mlp(self.embed(index))

    def node_embeddings(self) -> Dict[str, Tensor]:
        return {r: self.encoders[r](self._rows(r, None)) for r in self.roots}


def build(ctx: BaselineContext) -> BaselineModel:
    return SeHGNN(ctx)
