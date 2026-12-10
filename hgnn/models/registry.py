import copy
import importlib
import os
from typing import Dict

import yaml

BASELINES = (
    'gcn', 'gat', 'rgcn', 'han', 'gtn', 'hetgnn', 'magnn', 'hgt', 'mhnf', 'shgnn',
    'heco', 'gtc', 'mv_hgnn', 'hgnn_nhsa', 'simple_hgnn', 'sehgnn', 'gatne',
)

_ROOT = os.path.dirname(os.path.abspath(__file__))


def baseline_key(name: str) -> str:
    return str(name).lower().replace('-', '_')


def is_baseline(name: str) -> bool:
    return baseline_key(name) in BASELINES


def load_baseline(name: str):
    key = baseline_key(name)
    if key not in BASELINES:
        raise KeyError(f'unknown baseline {name!r}; available: {list(BASELINES)}')
    return importlib.import_module(f'hgnn.models.{key}.model')


def _merge_strict(base: dict, update: dict, path: str) -> dict:
    for key, value in update.items():
        if key not in base:
            raise KeyError(f"unknown key '{path}.{key}'")
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge_strict(base[key], value, f'{path}.{key}')
        else:
            base[key] = copy.deepcopy(value)
    return base


def baseline_config(name: str, dataset: str) -> Dict:
    key = baseline_key(name)
    with open(os.path.join(_ROOT, key, 'config.yaml'), encoding='utf-8') as fh:
        raw = yaml.safe_load(fh) or {}
    per_dataset = raw.pop('datasets', None) or {}
    unknown = set(raw) - {'model', 'train', 'probe'}
    if unknown:
        raise KeyError(f'unknown sections {sorted(unknown)} in {key}/config.yaml')
    cfg = {'model': {}, 'train': {}, 'probe': {}}
    cfg.update(copy.deepcopy(raw))
    ds_key = str(dataset).lower().replace('-', '_')
    if ds_key in per_dataset:
        _merge_strict(cfg, per_dataset[ds_key], f'{key}.datasets.{ds_key}')
    return cfg


__all__ = ['BASELINES', 'baseline_config', 'baseline_key', 'is_baseline', 'load_baseline']
