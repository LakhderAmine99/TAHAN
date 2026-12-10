from typing import List, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
from torch_geometric.data import HeteroData

EdgeType = Tuple[str, str, str]
TypePair = Tuple[str, str]
MetaPath = Union[str, Sequence[str], Sequence[EdgeType]]


def parse_metapath(metapath: MetaPath) -> List[Union[TypePair, EdgeType]]:
    if isinstance(metapath, str):
        metapath = metapath.split('-')
    metapath = list(metapath)
    if not metapath:
        raise ValueError('empty metapath')
    if all(isinstance(t, str) for t in metapath):
        if len(metapath) < 2:
            raise ValueError(f'metapath {metapath} needs at least two node types')
        return [(metapath[k], metapath[k + 1]) for k in range(len(metapath) - 1)]
    steps = [tuple(e) for e in metapath]
    for k, e in enumerate(steps):
        if len(e) != 3:
            raise ValueError(f'step {e} of metapath is not an edge type')
        if k > 0 and steps[k - 1][2] != e[0]:
            raise ValueError(f'metapath is not connected at step {k}: {steps}')
    return steps


def metapath_name(metapath: MetaPath) -> str:
    steps = parse_metapath(metapath)
    types = [steps[0][0]] + [s[-1] for s in steps]
    return ''.join(t[0].upper() for t in types)


def relation_matrix(data: HeteroData, step: Union[TypePair, EdgeType]
                    ) -> sp.csr_matrix:
    if len(step) == 3:
        edge_types = [tuple(step)]
        src, dst = step[0], step[2]
    else:
        src, dst = step
        edge_types = [et for et in data.edge_types
                      if et[0] == src and et[2] == dst]
    if not edge_types:
        raise KeyError(f'no relation from {src!r} to {dst!r} in the graph '
                       f'(edge types: {data.edge_types})')
    rows, cols = [], []
    for et in edge_types:
        ei = data[et].edge_index
        rows.append(ei[0].cpu().numpy())
        cols.append(ei[1].cpu().numpy())
    row, col = np.concatenate(rows), np.concatenate(cols)
    shape = (data[src].num_nodes, data[dst].num_nodes)
    mat = sp.csr_matrix((np.ones(row.size, dtype=np.float32), (row, col)),
                        shape=shape)
    mat.sum_duplicates()
    mat.data[:] = 1.0
    return mat
