import copy
import importlib
import os
from typing import Dict, Optional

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


def load_baseline(name: str, task: Optional[str] = None):
    key = baseline_key(name)
    if key not in BASELINES:
        raise KeyError(f'unknown baseline {name!r}; available: {list(BASELINES)}')
    module = importlib.import_module(f'hgnn.models.{key}.model')
    if task is not None and task not in module.TASKS:
        raise ValueError(f'{name} supports {", ".join(module.TASKS)}, requested {task}')
    return module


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
    cfg = {
        'model': {},
        'train': {'optimizer': 'adam', 'lr': 0.005, 'weight_decay': 0.001,
                  'epochs': 300, 'patience': 100, 'batch_size': None},
        'probe': {},
    }
    for section, params in raw.items():
        cfg[section].update(copy.deepcopy(params))
    ds_key = str(dataset).lower().replace('-', '_')
    if ds_key in per_dataset:
        _merge_strict(cfg, per_dataset[ds_key], f'{key}.datasets.{ds_key}')
    return cfg


__all__ = ['BASELINES', 'baseline_config', 'baseline_key', 'is_baseline', 'load_baseline']
