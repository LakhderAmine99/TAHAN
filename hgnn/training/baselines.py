import time
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hgnn.datasets.base import (LinkPredictionDataset, NodeClassificationDataset,
                                random_split)
from hgnn.models.common import BaselineContext, BaselineModel, BilinearDecoder
from hgnn.models.registry import load_baseline
from hgnn.models.tahan import DECODERS
from hgnn.training.common import BestCheckpoint, EpochTimer, count_parameters
from hgnn.training.link_prediction import prepare_link_data, score_pairs
from hgnn.training.metrics import classification_scores, clustering_scores
from hgnn.utils import set_seed


def _metapaths(cfg: dict, root: str) -> Dict[str, list]:
    mps = cfg['neighborhood']['metapaths']
    return dict(mps) if isinstance(mps, dict) else {root: list(mps)}


def _optimizer(model: BaselineModel, train_cfg: dict):
    groups = model.parameter_groups(train_cfg)
    name = train_cfg.get('optimizer', 'adam').lower()
    if name == 'adam':
        return torch.optim.Adam(groups, lr=train_cfg['lr'])
    if name == 'adamw':
        return torch.optim.AdamW(groups, lr=train_cfg['lr'])
    raise ValueError(f'unknown optimizer {name!r}')


def _scheduler(optimizer, train_cfg: dict, steps: int):
    sched = train_cfg.get('scheduler')
    if not sched:
        return None
    if sched == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, total_steps=max(steps, 2), max_lr=train_cfg['max_lr'],
            pct_start=train_cfg.get('pct_start', 0.05))
    raise ValueError(f'unknown scheduler {sched!r}')


class _Selector:
    def __init__(self, metric: str, patience: Optional[int]):
        self.metric = metric
        self.check = BestCheckpoint(patience)

    def update(self, scores: Dict[str, float], epoch: int, model: nn.Module) -> bool:
        value = -scores['loss'] if self.metric in ('val_loss', 'loss') else scores[self.metric]
        return self.check.update(value, epoch, model)


def _batches(index: np.ndarray, batch_size: Optional[int], gen: torch.Generator):
    if not batch_size or batch_size >= len(index):
        yield index
        return
    perm = index[torch.randperm(len(index), generator=gen).numpy()]
    for start in range(0, len(perm), batch_size):
        yield perm[start:start + batch_size]


@torch.no_grad()
def _infer(model: BaselineModel, ids: np.ndarray, batch_size: Optional[int], device,
           fn: str) -> Tensor:
    model.eval()
    step = batch_size or len(ids)
    out = []
    for start in range(0, len(ids), step):
        idx = torch.as_tensor(ids[start:start + step], device=device)
        out.append(getattr(model, fn)(idx).float().cpu())
    return torch.cat(out)


def linear_probe(emb: Tensor, labels: Tensor, split: Dict[str, np.ndarray],
                 num_classes: int, probe_cfg: dict, seed: int, device) -> Dict:
    torch.manual_seed(seed)
    emb = emb.to(device)
    y = labels.to(device)
    clf = nn.Linear(emb.size(1), num_classes).to(device)
    nn.init.xavier_uniform_(clf.weight)
    nn.init.zeros_(clf.bias)
    opt = torch.optim.Adam(clf.parameters(), lr=probe_cfg['lr'],
                           weight_decay=probe_cfg['weight_decay'])
    tr = torch.as_tensor(split['train'], device=device)
    va = torch.as_tensor(split['val'], device=device)
    best, best_val = BestCheckpoint(None), None
    for epoch in range(1, probe_cfg['epochs'] + 1):
        clf.train()
        opt.zero_grad()
        F.cross_entropy(clf(emb[tr]), y[tr]).backward()
        opt.step()
        clf.eval()
        with torch.no_grad():
            pred = clf(emb[va]).argmax(-1).cpu()
        val = classification_scores(labels[split['val']], pred)
        best.update(val['macro_f1'], epoch, clf)
        if best.best_epoch == epoch:
            best_val = val
    clf.load_state_dict(best.state)
    with torch.no_grad():
        test = torch.as_tensor(split['test'], device=device)
        pred = clf(emb[test]).argmax(-1).cpu()
    return {'val': best_val, 'test': classification_scores(labels[split['test']], pred)}


def _context(cfg, ds, task, graph, roots, metapaths, seed, device, labels=None,
             train_index=None, num_classes=None) -> BaselineContext:
    return BaselineContext(task=task, graph=graph, features=ds.features,
                           num_nodes=ds.num_nodes, roots=roots, metapaths=metapaths,
                           params=cfg['baseline']['model'], num_classes=num_classes,
                           labels=labels, train_index=train_index, seed=seed,
                           device=device)


def _train_ssl(model: BaselineModel, train_cfg: dict, log, timer: EpochTimer,
               val_fn: Optional[Callable[[], Dict[str, float]]] = None) -> int:
    optimizer = _optimizer(model, train_cfg)
    metric = train_cfg.get('select', 'loss')
    sel = _Selector(metric, train_cfg.get('patience'))
    for epoch in range(1, train_cfg['epochs'] + 1):
        model.train()
        model.on_epoch_start(epoch, optimizer)
        timer.start()
        total, count = 0.0, 0
        for batch in model.ssl_batches():
            optimizer.zero_grad(set_to_none=True)
            loss = model.ssl_loss(batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
            count += 1
        if not count:
            raise ValueError('self-supervised training found no context pairs in the training graph')
        timer.stop()
        scores = {'loss': total / count}
        if val_fn is not None and metric != 'loss':
            scores.update(val_fn())
        if epoch == 1 or epoch % 20 == 0:
            log(f'  epoch {epoch:4d} ssl loss {total / count:.4f}')
        if sel.update(scores, epoch, model):
            log(f'  early stop at epoch {epoch} (best {sel.check.best_epoch})')
            break
    model.load_state_dict(sel.check.state)
    return sel.check.best_epoch


# pylint: disable=too-many-locals,too-many-statements,too-many-branches
def run_node_classification(cfg: dict, ds: NodeClassificationDataset, seed: int,
                            device: torch.device, dry_run: bool = False,
                            log: Callable[[str], None] = print) -> Dict:
    set_seed(seed)
    name = cfg['model']['name']
    module = load_baseline(name, 'node_classification')
    train_cfg = cfg['baseline']['train']
    labels = ds.labels
    split = random_split(ds.labeled_index, cfg['split'], seed)
    split_np = {k: v.numpy() for k, v in split.items()}
    log('  split: ' + ', '.join(f'{k} {len(v):,}' for k, v in split_np.items()))

    t0 = time.perf_counter()
    ctx = _context(cfg, ds, 'node_classification', ds.graph, [ds.target_type],
                   _metapaths(cfg, ds.target_type), seed, device, labels=labels,
                   train_index=split['train'], num_classes=ds.num_classes)
    model = module.build(ctx).to(device)
    preprocess = time.perf_counter() - t0
    result = {'seed': seed, 'model': name, 'num_parameters': count_parameters(model),
              'preprocess_seconds': preprocess,
              'split_sizes': {k: int(len(v)) for k, v in split_np.items()}}
    log(f'  {name}: {result["num_parameters"]:,} parameters, '
        f'preprocessing {preprocess:.2f}s')
    y_dev = labels.to(device)
    batch_size = train_cfg.get('batch_size')
    eval_bs = train_cfg.get('eval_batch_size') or batch_size

    if dry_run:
        model.train()
        ids = split_np['train'][:min(512, len(split_np['train']))]
        idx = torch.as_tensor(ids, device=device)
        loss = model.ssl_loss() if model.self_supervised else model.classification_loss(idx, y_dev[idx])
        loss.backward()
        model.zero_grad(set_to_none=True)
        emb = _infer(model, split_np['val'][:512], eval_bs, device, 'embed')
        if not model.self_supervised:
            logits = _infer(model, split_np['val'][:512], eval_bs, device, 'logits')
            result['logits_shape'] = list(logits.shape)
        result.update({'dry_run': True, 'loss': loss.item(),
                       'embedding_shape': list(emb.shape)})
        log(f'  dry run OK: loss {loss.item():.4f}, embeddings {list(emb.shape)}')
        return result

    timer = EpochTimer()
    if model.self_supervised:
        best_epoch = _train_ssl(model, train_cfg, log, timer)
        emb = _infer(model, np.arange(ds.num_nodes[ds.target_type]), eval_bs, device, 'embed')
        probe = linear_probe(emb, labels, split_np, ds.num_classes,
                             cfg['baseline']['probe'], seed, device)
        val, test = probe['val'], probe['test']
    else:
        optimizer = _optimizer(model, train_cfg)
        steps_per_epoch = max(1, int(np.ceil(len(split_np['train']) / batch_size))) \
            if batch_size else 1
        scheduler = _scheduler(optimizer, train_cfg, train_cfg['epochs'] * steps_per_epoch)
        sel = _Selector(train_cfg.get('select', 'val_loss'), train_cfg.get('patience'))
        gen = torch.Generator().manual_seed(seed)
        val_t = torch.as_tensor(split_np['val'])
        for epoch in range(1, train_cfg['epochs'] + 1):
            model.train()
            model.on_epoch_start(epoch, optimizer)
            timer.start()
            total = 0.0
            for ids in _batches(split_np['train'], batch_size, gen):
                idx = torch.as_tensor(ids, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.classification_loss(idx, y_dev[idx])
                loss.backward()
                if train_cfg.get('clip'):
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg['clip'])
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                total += loss.item() * len(ids)
            timer.stop()
            logits = _infer(model, split_np['val'], eval_bs, device, 'logits')
            val = classification_scores(labels[val_t], logits.argmax(-1))
            val['loss'] = float(F.nll_loss(F.log_softmax(logits, -1), labels[val_t]))
            if epoch == 1 or epoch % 20 == 0:
                log(f'  epoch {epoch:4d} loss {total / len(split_np["train"]):.4f} '
                    f'val loss {val["loss"]:.4f} macro {val["macro_f1"]:.2f} '
                    f'micro {val["micro_f1"]:.2f}')
            if sel.update(val, epoch, model):
                log(f'  early stop at epoch {epoch} (best {sel.check.best_epoch})')
                break
        model.load_state_dict(sel.check.state)
        best_epoch = sel.check.best_epoch
        logits = _infer(model, split_np['val'], eval_bs, device, 'logits')
        val = classification_scores(labels[split['val']], logits.argmax(-1))
        logits = _infer(model, split_np['test'], eval_bs, device, 'logits')
        test = classification_scores(labels[split['test']], logits.argmax(-1))

    result.update({'best_epoch': best_epoch, 'epoch_seconds': timer.mean,
                   'val': val, 'test': test, **test})
    log(f'  test macro {test["macro_f1"]:.2f} micro {test["micro_f1"]:.2f} '
        f'(epoch {best_epoch})')

    clu_cfg = cfg['clustering']
    if clu_cfg['enabled']:
        ids = split_np['test'] if clu_cfg['nodes'] == 'test' else ds.labeled_index.numpy()
        emb = _infer(model, ids, eval_bs, device, 'embed')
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
    name = cfg['model']['name']
    module = load_baseline(name, 'link_prediction')
    train_cfg = cfg['baseline']['train']
    ld = prepare_link_data(cfg, ds, seed, log)
    src_t, dst_t = ds.target
    t0 = time.perf_counter()
    ctx = _context(cfg, ds, 'link_prediction', ld.graph, ld.roots, ld.metapaths,
                   seed, device)
    ctx.params = dict(ctx.params, link_target=(src_t, dst_t),
                      target_edge_type=ds.target_edge_types[0])
    model = module.build(ctx).to(device)
    preprocess = time.perf_counter() - t0

    decoder_name = cfg['baseline']['model'].get('decoder') or cfg['model']['decoder']
    partial = getattr(model, 'partial_embeddings', False)
    eval_bs = train_cfg.get('eval_batch_size') or 4096

    def embed(node_type: str, ids: Tensor, chunk: Optional[int] = None) -> Tensor:
        uniq, inv = torch.unique(ids, return_inverse=True)
        step = chunk or uniq.numel()
        z = torch.cat([model.embed_nodes(node_type, uniq[i:i + step])
                       for i in range(0, uniq.numel(), step)])
        return z[inv]

    with torch.no_grad():
        model.eval()
        probe = torch.zeros(1, dtype=torch.long, device=device)
        dim = (embed(src_t, probe) if partial else model.node_embeddings()[src_t]).size(-1)
    decoders = dict(DECODERS, bilinear=BilinearDecoder)
    decoder = model.build_decoder(decoder_name, dim)
    if decoder is None:
        decoder = (decoders[decoder_name](dim) if decoder_name in ('distmult', 'bilinear')
                   else decoders[decoder_name]())
    decoder = decoder.to(device)
    model.add_module('lp_decoder', decoder)

    def score(z: Dict[str, Tensor], s: Tensor, d: Tensor) -> Tensor:
        return decoder(z[src_t][s], z[dst_t][d])

    @torch.no_grad()
    def evaluate(pairs) -> Dict[str, float]:
        model.eval()
        s, d, y = pairs
        s, d = s.to(device), d.to(device)
        if partial:
            logit = decoder(embed(src_t, s, eval_bs), embed(dst_t, d, eval_bs)).cpu()
        else:
            logit = score(model.node_embeddings(), s, d).cpu()
        out = score_pairs(logit.numpy(), pairs)
        out['loss'] = float(F.binary_cross_entropy_with_logits(
            logit, torch.as_tensor(y, dtype=logit.dtype)))
        return out

    tr_s, tr_d = ld.train_pos[0].to(device), ld.train_pos[1].to(device)

    def supervised_loss(index: Optional[Tensor] = None,
                        neg: Optional[Tensor] = None) -> Tensor:
        s, d = (tr_s, tr_d) if index is None else (tr_s[index], tr_d[index])
        if neg is None:
            neg = ld.train_negatives().to(device)
            neg = neg if index is None else neg[index]
        if partial:
            z_s = embed(src_t, s)
            z_d = embed(dst_t, torch.cat([d, neg]))
            p, n = decoder(z_s, z_d[:d.numel()]), decoder(z_s, z_d[d.numel():])
        else:
            z = model.node_embeddings()
            own = model.link_loss(s, d, neg, lambda a, b: score(z, a, b))
            if own is not None:
                return own
            p, n = score(z, s, d), score(z, s, neg)
        return (F.binary_cross_entropy_with_logits(p, torch.ones_like(p))
                + F.binary_cross_entropy_with_logits(n, torch.zeros_like(n)))

    result = {'seed': seed, 'model': name, 'num_parameters': count_parameters(model),
              'preprocess_seconds': preprocess, 'decoder': decoder_name,
              'num_test_pairs': int(ld.test_pairs[2].size)}
    log(f'  {name}: {result["num_parameters"]:,} parameters, decoder {decoder_name}, '
        f'preprocessing {preprocess:.2f}s')

    if dry_run:
        model.train()
        idx = torch.arange(min(64, ld.train_pos.size(1)), device=device) if partial else None
        loss = model.ssl_loss() if model.self_supervised else supervised_loss(idx)
        loss.backward()
        model.zero_grad(set_to_none=True)
        val = evaluate(ld.val_pairs)
        result.update({'dry_run': True, 'loss': loss.item(), 'val_untrained': val})
        log(f'  dry run OK: loss {loss.item():.4f}, untrained val ROC-AUC {val["roc_auc"]:.2f}')
        return result

    timer = EpochTimer()
    select = cfg['link_prediction']['select_metric']
    if model.self_supervised:
        train_cfg = dict(train_cfg, select=train_cfg.get('select', select))
        best_epoch = _train_ssl(model, train_cfg, log, timer,
                                val_fn=lambda: evaluate(ld.val_pairs))
    else:
        optimizer = _optimizer(model, train_cfg)
        bs = train_cfg.get('batch_size')
        steps = int(np.ceil(ld.train_pos.size(1) / bs)) if bs else 1
        scheduler = _scheduler(optimizer, train_cfg, train_cfg['epochs'] * steps)
        sel = _Selector(train_cfg.get('select', select), train_cfg.get('patience'))
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(1, train_cfg['epochs'] + 1):
            model.train()
            model.on_epoch_start(epoch, optimizer)
            timer.start()
            neg_all = ld.train_negatives().to(device)
            for ids in _batches(np.arange(ld.train_pos.size(1)), train_cfg.get('batch_size'),
                                gen):
                idx = torch.as_tensor(ids, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = supervised_loss(idx, neg_all[idx])
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            timer.stop()
            val = evaluate(ld.val_pairs)
            if epoch == 1 or epoch % 20 == 0:
                log(f'  epoch {epoch:4d} loss {loss.item():.4f} val ROC-AUC '
                    f'{val["roc_auc"]:.2f} MRR {val["mrr"]:.2f}')
            if sel.update(val, epoch, model):
                log(f'  early stop at epoch {epoch} (best {sel.check.best_epoch})')
                break
        model.load_state_dict(sel.check.state)
        best_epoch = sel.check.best_epoch

    val, test = evaluate(ld.val_pairs), evaluate(ld.test_pairs)
    result.update({'best_epoch': best_epoch, 'epoch_seconds': timer.mean,
                   'val': val, 'test': test, **test})
    log(f'  test ROC-AUC {test["roc_auc"]:.2f} MRR {test["mrr"]:.2f} (epoch {best_epoch})')
    return result


TASKS = {
    'node_classification': run_node_classification,
    'link_prediction': run_link_prediction,
}
