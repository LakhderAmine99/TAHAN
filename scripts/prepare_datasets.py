import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pylint: disable=wrong-import-position
from hgnn.datasets import LinkPredictionDataset, load_dataset

EXPECTED = {
    'dblp': {
        'nodes': {'paper': 14328, 'author': 4057, 'conference': 20, 'term': 7723},
        'relations': {('paper', 'author'): 19645, ('paper', 'conference'): 14328,
                      ('paper', 'term'): 85810},
        'features': {'author': 334}, 'classes': 4,
    },
    'imdb': {
        'nodes': {'movie': 4278, 'actor': 5257, 'director': 2081},
        'relations': {('movie', 'actor'): 12828, ('movie', 'director'): 4278},
        'features': {'movie': 3066}, 'classes': 3,
    },
    'acm': {
        'nodes': {'paper': 3025, 'author': 5959, 'subject': 56, 'term': 1902},
        'relations': {('paper', 'author'): 9949, ('paper', 'subject'): 3025,
                      ('paper', 'term'): 255619},
        'features': {'paper': 1902}, 'classes': 3,
    },
    'aminer': {
        'nodes': {'paper': 6564, 'author': 13329, 'reference': 35890},
        'relations': {('paper', 'author'): 18007, ('paper', 'reference'): 58831},
        'features': {}, 'classes': 4,
    },
    'aminer_large': {
        'nodes': {'paper': 3194405, 'author': 1693531, 'venue': 3883},
        'relations': {('paper', 'author'): 9323605, ('paper', 'venue'): 3194405},
        'features': {}, 'classes': 8, 'labeled': 246678,
    },
    'pubmed': {
        'nodes': {'gene': 13561, 'disease': 20163, 'chemical': 26522, 'species': 2863},
        'total_nodes': 63109, 'total_edges': 244986, 'relation_types': 10,
        'features': {'gene': 200, 'disease': 200, 'chemical': 200, 'species': 200},
        'test_links': 8528,
    },
    'lastfm': {
        'nodes': {'user': 1892, 'artist': 17632, 'tag': 1088},
        'total_nodes': 20612, 'total_edges': 141521, 'relation_types': 3,
        'features': {}, 'test_links': 18567,
    },
}


def _pair_count(graph, a, b) -> int:
    best = 0
    for s, rel, d in graph.edge_types:
        if rel.startswith('rev_'):
            continue
        if {s, d} == {a, b}:
            best = max(best, int(graph[(s, rel, d)].edge_index.size(1)))
    return best


def check(name: str, ds) -> list:
    exp = EXPECTED[name]
    rows = []

    def row(what, got, want):
        rows.append((what, got, want, 'OK' if got == want else 'MISMATCH'))

    for t, n in exp['nodes'].items():
        row(f'#{t}', ds.num_nodes.get(t), n)
    for t, dim in exp['features'].items():
        x = ds.features.get(t)
        row(f'{t} feature dim', None if x is None else int(x.size(-1)), dim)
    if isinstance(ds, LinkPredictionDataset):
        g = ds.graph
        n_edges = sum(int(g[et].edge_index.size(1)) for et in g.edge_types
                      if not et[1].startswith('rev_')) + int(ds.test_pos.size(1))
        n_rel = len({et[1] for et in g.edge_types if not et[1].startswith('rev_')})
        row('#nodes', sum(ds.num_nodes.values()), exp['total_nodes'])
        row('#edges (incl. test)', n_edges, exp['total_edges'])
        row('#relation types', n_rel, exp['relation_types'])
        row('#test links', int(ds.test_pos.size(1)), exp['test_links'])
    else:
        for (a, b), n in exp['relations'].items():
            row(f'{a}-{b}', _pair_count(ds.graph, a, b), n)
        row('#classes', ds.num_classes, exp['classes'])
        if 'labeled' in exp:
            row('#labeled targets', int(ds.labeled_index.numel()), exp['labeled'])
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Check the datasets against Tables 1 and 2.')
    p.add_argument('datasets', nargs='*', default=list(EXPECTED))
    p.add_argument('--root', default='data')
    args = p.parse_args(argv)

    failed = []
    for name in args.datasets:
        print(f'=== {name}')
        t0 = time.perf_counter()
        try:
            ds = load_dataset(name, args.root)
        except FileNotFoundError as err:
            print(f'  MISSING: {err}')
            failed.append(name)
            continue
        print(f'  loaded in {time.perf_counter() - t0:.1f}s')
        for what, got, want, status in check(name, ds):
            print(f'  {what:28s} {str(got):>10s}  (paper {want})  {status}')
            if status != 'OK':
                failed.append(name)
    print()
    print('all datasets match Tables 1-2' if not failed
          else f'problems with: {sorted(set(failed))}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
