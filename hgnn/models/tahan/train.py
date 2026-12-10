import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from hgnn.datasets.base import (LinkPredictionDataset, NodeClassificationDataset,
                                random_split)
from hgnn.models.tahan.model import TAHAN, TAHANLinkPredictor
from hgnn.models.tahan.neighborhood import MetaPathTransform, TypedNeighborhood
from hgnn.training.common import BestCheckpoint, EpochTimer, count_parameters
from hgnn.training.link_prediction import prepare_link_data, score_pairs
from hgnn.training.metrics import classification_scores, clustering_scores
from hgnn.utils import set_seed


def build_neighborhood(cfg: dict, graph: HeteroData, metapaths: Sequence,
                       root: str, seed: int,
                       target_index: Optional[np.ndarray] = None,
                       verbose: bool = False):
    nb_cfg = cfg['neighborhood']
    transform = MetaPathTransform(
        metapaths=metapaths,
        max_sampled_neighbors=nb_cfg['k_max'],
        with_direct_neighbors=nb_cfg['with_direct_neighbors'],
        target_index=target_index,
        sample_intermediate=nb_cfg['sample_intermediate'],
        step_budget=nb_cfg['step_budget'],
        block_size=nb_cfg['block_size'],
        seed=seed if nb_cfg['resample_per_run'] else cfg['seed'],
        verbose=verbose,
    )
    neighborhoods: Dict[str, TypedNeighborhood] = transform.neighborhoods(graph)
    if root not in neighborhoods:
        raise ValueError(f'no metapath starts at the target type {root!r}: '
                         f'{transform.metapath_names}')
    extra = sorted(set(neighborhoods) - {root})
    if extra:
        raise ValueError(f'metapaths for {root!r} must all start at {root!r}; '
                         f'found heads {extra}')
    return neighborhoods[root], transform.stats


def model_kwargs(cfg: dict) -> dict:
    m = cfg['model']
    return dict(
        hidden_channels=m['hidden_channels'], heads=m['heads'],
        negative_slope=m['negative_slope'], attn_dropout=m['attn_dropout'],
        fusion_channels=m['fusion_channels'], fusion_readout=m['fusion_readout'],
        uniform_type_specific=m['uniform_type_specific'],
        mean_type_aware=m['mean_type_aware'], normalize=m['normalize'],
        activation=m['activation'], embedding_dim=m['embedding_dim'],
    )


class _TAHANRunner:
    def __init__(self, cfg, ds: NodeClassificationDataset, seed, device, log):
        nb_cfg = cfg['neighborhood']
        labeled = ds.labeled_index.numpy()
        target_index = labeled if nb_cfg['target_rows'] == 'labeled' else None
        t0 = time.perf_counter()
        self.nb, self.nb_stats = build_neighborhood(
            cfg, ds.graph, nb_cfg['metapaths'], ds.target_type, seed,
            target_index=target_index, verbose=False)
        self.preprocess_seconds = time.perf_counter() - t0
        log(f'  neighborhoods ({self.preprocess_seconds:.2f}s): '
            + ', '.join(f'{ds.target_type}->{t}: {n:,}' for t, n in self.nb.num_pairs().items()))

        used = None
        if cfg['compact_embeddings']:
            used = self.nb.used_nodes()
            tgt = ds.target_type
            used[tgt] = np.union1d(used.get(tgt, np.zeros(0, dtype=np.int64)), labeled)
        self.model = TAHAN(
            num_nodes=ds.num_nodes, features=ds.features,
            target_type=ds.target_type, neighbor_types=self.nb.neighbor_types,
            num_classes=ds.num_classes,
            mlp_hidden=cfg['model']['mlp_hidden'], mlp_layers=cfg['model']['mlp_layers'],
            mlp_dropout=cfg['model']['mlp_dropout'], used_nodes=used,
            **model_kwargs(cfg)).to(device)
        self.batch_size = cfg['optim']['batch_size']
        self.eval_batch_size = cfg['optim']['eval_batch_size'] or None

    def train_batches(self, train_idx: np.ndarray, gen: torch.Generator):
        if not self.batch_size:
            yield train_idx, self.nb.batch(train_idx, cache_key='train')
            return
        perm = train_idx[torch.randperm(len(train_idx), generator=gen).numpy()]
        for start in range(0, len(perm), self.batch_size):
            ids = perm[start:start + self.batch_size]
            yield ids, self.nb.batch(ids)

    @torch.no_grad()
    def infer(self, ids: np.ndarray, key: Optional[str] = None):
        self.model.eval()
        step = self.eval_batch_size or len(ids)
        logits, emb = [], []
        for start in range(0, len(ids), step):
            chunk = ids[start:start + step]
            cache = key if (key and step >= len(ids)) else None
            z = self.model.embed(self.nb.batch(chunk, cache_key=cache))
            emb.append(z.cpu())
            logits.append(self.model.classifier(z).cpu())
        return torch.cat(logits), torch.cat(emb)

    def loss(self, batch, y):
        return F.cross_entropy(self.model(batch), y)


RUNNERS = {'tahan': _TAHANRunner}


# pylint: disable=too-many-locals,too-many-statements
def run_node_classification(cfg: dict, ds: NodeClassificationDataset, seed: int,
                            device: torch.device, dry_run: bool = False,
                            log: Callable[[str], None] = print) -> Dict:
    set_seed(seed)
    labels = ds.labels
    split = random_split(ds.labeled_index, cfg['split'], seed)
    split_np = {k: v.numpy() for k, v in split.items()}
    log(f'  split: ' + ', '.join(f'{k} {len(v):,}' for k, v in split_np.items()))

    name = cfg['model']['name']
    if name not in RUNNERS:
        raise ValueError(f'unknown model {name!r}; use {sorted(RUNNERS)}')
    runner = RUNNERS[name](cfg, ds, seed, device, log)
    model = runner.model
    opt_cfg = cfg['optim']
    optimizer = torch.optim.Adam(
        model.parameter_groups(opt_cfg['weight_decay'], opt_cfg['fusion_weight_decay']),
        lr=opt_cfg['lr'])
    result = {
        'seed': seed,
        'num_parameters': count_parameters(model),
        'preprocess_seconds': runner.preprocess_seconds,
        'neighborhood': runner.nb_stats,
        'split_sizes': {k: int(len(v)) for k, v in split_np.items()},
    }
    y_dev = labels.to(device)
    gen = torch.Generator().manual_seed(seed)

    if dry_run:
        model.train()
        ids = split_np['train'][:min(512, len(split_np['train']))]
        batch = runner.nb.batch(ids)
        loss = runner.loss(batch, y_dev[torch.as_tensor(ids, device=device)])
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
        logits, emb = runner.infer(split_np['val'][:min(512, len(split_np['val']))])
        result.update({'dry_run': True, 'loss': float(loss),
                       'logits_shape': list(logits.shape),
                       'embedding_shape': list(emb.shape)})
        log(f'  dry run OK: loss {float(loss):.4f}, '
            f'{result["num_parameters"]:,} parameters, embeddings {list(emb.shape)}')
        return result

    best = BestCheckpoint(opt_cfg['patience'])
    timer = EpochTimer()
    select = opt_cfg['select_metric']
    for epoch in range(1, opt_cfg['epochs'] + 1):
        model.train()
        timer.start()
        total = 0.0
        for ids, batch in runner.train_batches(split_np['train'], gen):
            optimizer.zero_grad(set_to_none=True)
            loss = runner.loss(batch if batch is not None else ids,
                               y_dev[torch.as_tensor(ids, device=device)])
            loss.backward()
            optimizer.step()
            total += float(loss) * len(ids)
        timer.stop()
        if epoch % opt_cfg['eval_every'] and epoch != opt_cfg['epochs']:
            continue
        logits, _ = runner.infer(split_np['val'], key='val')
        val = classification_scores(labels[split['val']], logits.argmax(-1))
        if epoch == 1 or epoch % 20 == 0:
            log(f'  epoch {epoch:4d} loss {total / len(split_np["train"]):.4f} '
                f'val macro {val["macro_f1"]:.2f} micro {val["micro_f1"]:.2f}')
        if best.update(val[select], epoch, model):
            log(f'  early stop at epoch {epoch} (best {best.best_epoch})')
            break

    model.load_state_dict(best.state)
    logits, _ = runner.infer(split_np['val'], key='val')
    val = classification_scores(labels[split['val']], logits.argmax(-1))
    logits, _ = runner.infer(split_np['test'], key='test')
    test = classification_scores(labels[split['test']], logits.argmax(-1))
    result.update({'best_epoch': best.best_epoch, 'epoch_seconds': timer.mean,
                   'val': val, 'test': test, **test})
    log(f'  test macro {test["macro_f1"]:.2f} micro {test["micro_f1"]:.2f} '
        f'(epoch {best.best_epoch})')

    clu_cfg = cfg['clustering']
    if clu_cfg['enabled']:
        ids = split_np['test'] if clu_cfg['nodes'] == 'test' else ds.labeled_index.numpy()
        _, emb = runner.infer(ids)
        clu = clustering_scores(emb.numpy(), labels[ids].numpy(), ds.num_classes,
                                seed=seed, n_init=clu_cfg['n_init'])
        result.update({'nmi': clu['nmi'], 'ari': clu['ari']})
        log(f'  clustering NMI {clu["nmi"]:.2f} ARI {clu["ari"]:.2f}')
    return result


# pylint: disable=too-many-locals,too-many-statements
def run_link_prediction(cfg: dict, ds: LinkPredictionDataset, seed: int,
                        device: torch.device, dry_run: bool = False,
                        log: Callable[[str], None] = print) -> Dict:
    set_seed(seed)
    lp_cfg, opt_cfg = cfg['link_prediction'], cfg['optim']
    src_t, dst_t = ds.target
    sym = ds.symmetric
    ld = prepare_link_data(cfg, ds, seed, log)
    graph, train_pos, metapaths, roots = ld.graph, ld.train_pos, ld.metapaths, ld.roots
    val_pairs, test_pairs = ld.val_pairs, ld.test_pairs
    missing = [r for r in roots if r not in metapaths]
    if missing:
        raise ValueError(f'neighborhood.metapaths needs an entry for {missing}')
    t0 = time.perf_counter()
    nbs, stats = {}, {}
    for root in roots:
        nbs[root], stats[root] = build_neighborhood(cfg, graph, metapaths[root], root, seed)
        log(f'  {root} neighborhoods: ' + ', '.join(
            f'{root}->{t}: {n:,}' for t, n in nbs[root].num_pairs().items()))
    preprocess = time.perf_counter() - t0

    model = TAHANLinkPredictor(
        num_nodes=ds.num_nodes, features=ds.features,
        neighbor_types={r: nbs[r].neighbor_types for r in roots},
        decoder=cfg['model']['decoder'], **model_kwargs(cfg)).to(device)
    optimizer = torch.optim.Adam(
        model.parameter_groups(opt_cfg['weight_decay'], opt_cfg['fusion_weight_decay']),
        lr=opt_cfg['lr'])
    batches = {r: nbs[r].batch(np.arange(ds.num_nodes[r]), cache_key='all') for r in roots}

    def embed():
        z = {r: model.embed(r, batches[r]) for r in roots}
        return z[src_t], z[dst_t if not sym else src_t]

    @torch.no_grad()
    def evaluate(p):
        model.eval()
        z_s, z_d = embed()
        s, d, _ = p
        score = model.score(z_s, z_d, s.to(device), d.to(device)).cpu().numpy()
        return score_pairs(score, p)

    result = {'seed': seed, 'num_parameters': count_parameters(model),
              'preprocess_seconds': preprocess, 'neighborhood': stats,
              'num_test_pairs': int(test_pairs[2].size)}
    tr_s, tr_d = train_pos[0].to(device), train_pos[1].to(device)

    def train_loss():
        z_s, z_d = embed()
        neg = ld.train_negatives().to(device)
        p = model.score(z_s, z_d, tr_s, tr_d)
        n = model.score(z_s, z_d, tr_s, neg)
        return (F.binary_cross_entropy_with_logits(p, torch.ones_like(p))
                + F.binary_cross_entropy_with_logits(n, torch.zeros_like(n)))

    if dry_run:
        model.train()
        loss = train_loss()
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
        val = evaluate(val_pairs)
        result.update({'dry_run': True, 'loss': float(loss), 'val_untrained': val})
        log(f'  dry run OK: loss {float(loss):.4f}, {result["num_parameters"]:,} '
            f'parameters, untrained val ROC-AUC {val["roc_auc"]:.2f}')
        return result

    best = BestCheckpoint(opt_cfg['patience'])
    timer = EpochTimer()
    select = lp_cfg['select_metric']
    for epoch in range(1, opt_cfg['epochs'] + 1):
        model.train()
        timer.start()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss()
        loss.backward()
        optimizer.step()
        timer.stop()
        if epoch % opt_cfg['eval_every'] and epoch != opt_cfg['epochs']:
            continue
        val = evaluate(val_pairs)
        if epoch == 1 or epoch % 20 == 0:
            log(f'  epoch {epoch:4d} loss {float(loss):.4f} val ROC-AUC '
                f'{val["roc_auc"]:.2f} MRR {val["mrr"]:.2f}')
        if best.update(val[select], epoch, model):
            log(f'  early stop at epoch {epoch} (best {best.best_epoch})')
            break

    model.load_state_dict(best.state)
    val, test = evaluate(val_pairs), evaluate(test_pairs)
    result.update({'best_epoch': best.best_epoch, 'epoch_seconds': timer.mean,
                   'val': val, 'test': test, **test})
    log(f'  test ROC-AUC {test["roc_auc"]:.2f} MRR {test["mrr"]:.2f} '
        f'(epoch {best.best_epoch})')
    return result


TASKS = {
    'node_classification': run_node_classification,
    'link_prediction': run_link_prediction,
}
