import copy
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

DEFAULTS: Dict[str, Any] = {
    'task': 'node_classification',
    'dataset': 'synthetic',
    'data_root': 'data',
    'runs': 10,
    'seed': 0,
    'device': 'auto',
    'output_dir': 'runs',
    'model': {
        'name': 'tahan',
        'hidden_channels': 256,
        'heads': 8,
        'negative_slope': 0.2,
        'attn_dropout': 0.6,
        'activation': 'relu',
        'fusion_readout': 'q',
        'fusion_channels': None,
        'embedding_dim': 64,
        'mlp_hidden': 128,
        'mlp_layers': 2,
        'mlp_dropout': 0.5,
        'variant': None,
        'uniform_type_specific': False,
        'mean_type_aware': False,
        'normalize': True,
        'decoder': 'dot',
    },
    'neighborhood': {
        'metapaths': [],
        'k_max': 100,
        'target_rows': 'all',
        'sample_intermediate': False,
        'step_budget': None,
        'block_size': 10000,
        'with_direct_neighbors': True,
        'resample_per_run': True,
    },
    'split': [0.2, 0.2, 0.6],
    'optim': {
        'lr': 0.005,
        'weight_decay': 0.001,
        'fusion_weight_decay': 0.0,
        'epochs': 300,
        'patience': 100,
        'select_metric': 'macro_f1',
        'batch_size': None,
        'eval_batch_size': 8192,
        'eval_every': 1,
    },
    'clustering': {
        'enabled': True,
        'n_init': 10,
        'nodes': 'labeled',
    },
    'link_prediction': {
        'val_ratio': 0.1,
        'negative_seed': 0,
        'select_metric': 'roc_auc',
    },
    'compact_embeddings': True,
    'baseline': {},
}

_FREE_KEYS = {('neighborhood', 'metapaths'), ('split',)}


def _merge(base: dict, update: dict, path=()) -> dict:
    for key, value in update.items():
        here = path + (key,)
        if key not in base:
            raise KeyError(f"unknown config key '{'.'.join(here)}'")
        if isinstance(base[key], dict) and isinstance(value, dict) and here not in _FREE_KEYS:
            _merge(base[key], value, here)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split('.')
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"unknown config key '{dotted}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key '{dotted}'")
    node[keys[-1]] = value


def apply_variant(cfg: dict) -> dict:
    variant = cfg['model'].get('variant')
    if variant in (None, 0, 'full', 'none'):
        return cfg
    variant = int(variant)
    if variant == 1:
        cfg['model']['uniform_type_specific'] = True
    elif variant == 2:
        cfg['model']['mean_type_aware'] = True
    elif variant == 3:
        cfg['model']['normalize'] = False
    else:
        raise ValueError(f'unknown variant {variant}; use 1, 2 or 3')
    return cfg


def _parse_overrides(overrides: Iterable[str]) -> List[Tuple[str, Any]]:
    out = []
    for item in overrides:
        if '=' not in item:
            raise ValueError(f'override {item!r} is not key=value')
        key, raw = item.split('=', 1)
        out.append((key.strip(), yaml.safe_load(raw)))
    return out


def load_config(path: Optional[str] = None, overrides: Iterable[str] = ()) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding='utf-8') as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    pairs = _parse_overrides(overrides)
    for key, value in pairs:
        if key in ('model.name', 'dataset'):
            _set_dotted(cfg, key, value)
    name = cfg['model']['name']
    if name != 'tahan':
        from hgnn.models.registry import baseline_config, baseline_key
        cfg['model']['name'] = baseline_key(name)
        cfg['baseline'] = baseline_config(name, cfg['dataset'])
    for key, value in pairs:
        if key != 'model.name':
            _set_dotted(cfg, key, value)
    # PyYAML can read learning rates such as 1e-3 as strings.
    if isinstance(cfg['optim']['lr'], str):
        cfg['optim']['lr'] = float(cfg['optim']['lr'])
    return apply_variant(cfg)


def dump_config(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)
