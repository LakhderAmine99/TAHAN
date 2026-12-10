# Type-Aware Heterogeneous Graph Attention Network (TAHAN)

TAHAN builds typed neighborhoods from every prefix of a set of metapaths,
merges co-typed prefixes, samples them with a degree-dependent Bernoulli
budget `K_max`, aggregates each typed neighborhood with GAT-style attention,
and fuses the resulting type-specific embeddings with per-node type-aware
attention.

## Layout

```
hgnn/
  models/tahan/
    neighborhood.py        Algorithm 1-2, Eqs. (1)-(3); AMiner-Large variant (Sec. 5.5)
    conv.py                Eqs. (5)-(13): type-specific + type-aware attention, L2 norm
    model.py               TAHAN (+ MLP head, Eq. 14), link predictor (dot / DistMult)
    train.py               node classification and link prediction loops
  models/<baseline>/       one folder per baseline: model.py, config.yaml (gcn, gat, rgcn,
                           han, gtn, magnn, hgt, shgnn, simple_hgnn, sehgnn)
  models/common.py         shared baseline pieces (inputs, collapsed graph, metapath adjacency)
  models/registry.py       baseline lookup and per-dataset baseline configs
  transforms/metapath.py   metapath parsing and relation matrices
  datasets/                DBLP, IMDB, ACM, AMiner, AMiner-Large, PubMed, LastFM, synthetic
  training/                checkpoints, link splits and negatives, metrics (F1, NMI/ARI,
                           ROC-AUC, HGB MRR), Welch+Holm; baselines.py runs every baseline
  config.py                defaults (Sec. 5.3) + YAML + --set overrides
configs/                   one YAML per dataset, values taken from the manuscript
scripts/                   dataset check, preprocessing time, sweeps, significance tests
tests/                     unit tests and end-to-end smoke tests (synthetic data)
main.py                    TrainRunner + command line
```

## Paper to code

| Manuscript | Code |
|---|---|
| Eq. (1), every prefix kept | `MetaPathTransform.neighborhoods`, `_blocked_product` |
| Eq. (2), merge of co-typed prefixes | `merged[pair] += 1[A_{P,k} > 0]` in `neighborhoods` (`keep_merged=True` exposes `W`) |
| Eq. (3) / Algorithm 2, Bernoulli `min(1, K_max/d_i)` | `bernoulli_sample` |
| Sec. 5.5, AMiner-Large construction | `target_rows: labeled`, `sample_intermediate: true`, `block_size` |
| Eq. (5), `M_tau` (no bias) | `TAHANConv.type_proj` |
| Eqs. (6)-(9), type-specific attention, K heads | `TypeSpecificAttentionAggregator` |
| Eqs. (10)-(12), per-node type-aware fusion from the raw input `h_i` | `TypeAwareAttentionAggregator` |
| Eq. (13), L2 normalization | `TAHANConv(normalize=True)` |
| Eq. (14), MLP 2x128, ReLU, dropout 0.5 | `models.tahan.build_mlp` |
| Eq. (15), K-means, NMI/ARI | `training.metrics.clustering_scores` |
| Sec. 5.3, weight decay 0 on fusion | `TAHAN.parameter_groups` |
| Sec. 5.7, HGB protocol, two-hop negatives, MRR | `training/link_prediction.py`, `metrics.hgb_mrr` |
| Variants #1 / #2 / #3 (Sec. 7.1) | `--set model.variant=1` / `2` / `3` |

Eq. (10) gives a vector of width `r`, but the softmax in Eq. (11) needs one
score per type. The default `model.fusion_readout: q` reduces the vector
with a learned `q`, as in `q^T tanh(W_tau[h_i || h_i^tau] + b_tau)`.
`fusion_readout: scalar` uses `r = 1` and the printed formula literally,
which caps the ratio between two type weights at about e^2 (roughly 7.4).

## Install

```bash
pip install -r requirements.txt
```

## Data

Everything is read from `data_root` (default `data/`, git-ignored):

```
data/
  DBLP/  IMDB/  HGB/acm/  AMiner/      # PyG, downloaded automatically
  AMinerHeCo/{pa.txt, pr.txt, labels.npy}  # HeCo release (github.com/liun-online/HeCo, data/aminer)
  HGB_LP/PubMed/{node.dat, link.dat, link.dat.test}   # HGB link prediction release
  HGB_LP/LastFM/{node.dat, link.dat, link.dat.test}
```

Check every dataset against Tables 1 and 2 (this also downloads the PyG datasets):

```bash
python scripts/prepare_datasets.py --root data
```

An existing data folder can be used directly with `--data-root <path>` (or `--root` for the scripts).

## Running

Check that a configuration is wired correctly. This loads the data, runs
Algorithm 1, builds the model and does one forward/backward pass. It does
not train and does not save anything:

```bash
python main.py --config configs/dblp.yaml --dry-run
```

Experiments (results go to `runs/<dataset>/`):

```bash
# Table 3 + Table 5 (classification and clustering, 10 runs)
python main.py --config configs/dblp.yaml
python main.py --config configs/imdb.yaml
python main.py --config configs/acm.yaml
python main.py --config configs/aminer.yaml

# Table 4 (AMiner-Large)
python main.py --config configs/aminer_large.yaml

# Table 6 (link prediction)
python main.py --config configs/pubmed.yaml
python main.py --config configs/lastfm.yaml

# Tables 8-9 (ablations)
python main.py --config configs/acm.yaml --set model.variant=1

# Figures 6, 7, 11 (sensitivity); the ACM budget sweep uses a 60/20/20 split
python scripts/sweep.py --figure 6  --config configs/dblp.yaml
python scripts/sweep.py --figure 7  --config configs/imdb.yaml
python scripts/sweep.py --figure 11 --config configs/acm.yaml --set split=[0.6,0.2,0.2]

# Figure 9 (preprocessing time at K_max = 300) and the Sec. 7.2 pair counts
python scripts/preprocessing_time.py
python scripts/preprocessing_time.py dblp acm imdb aminer --k-max 25 50 100 150 200 300

# Significance (two-sided Welch, Holm across the two metrics)
python scripts/significance.py runs/dblp/tahan-A.json runs/dblp/other-B.json
python scripts/significance.py runs/dblp/tahan-A.json --baseline macro_f1=94.75,0.50,10 micro_f1=95.12,0.20,10

# Baselines (settings from hgnn/models/<name>/config.yaml, overridable with baseline.*)
python main.py --config configs/dblp.yaml --model han
python main.py --config configs/dblp.yaml --model hgt --set baseline.model.hidden=64
```

Any config value can be overridden with `--set key=value`, for example
`--set neighborhood.k_max=50 runs=3 device=cuda`.

## Settings not stated in the manuscript

The configs mark these `NOT IN PAPER`. Report them, or change them to the
values actually used:

- epochs (300) and early-stopping patience (100), and the validation metric used to pick the checkpoint (Macro-F1);
- LeakyReLU slope (0.2) and the width `r` of Eq. (10) (= hidden width);
- hidden width for AMiner (128, read off Fig. 6) and AMiner-Large (128);
- AMiner-Large: input embedding width (64), row-block size (5000), mini-batch size (4096), and the intermediate budget (= `K_max`);
- `K_max` for link prediction (300; only Fig. 9 states a value);
- the artist metapaths of the LastFM artist encoder (`AUA`, `ATA`);
- K-means `n_init` (10) and the clustered nodes (all labeled targets).

## Tests

```bash
python -m pytest
```

The tests check Algorithm 1 against hand-computed neighborhoods, Eqs. (6)-(12)
against direct formulas, metrics, configs, and run every entry point
end to end on small synthetic graphs.

## Project notes

1. Basic proof of concept for the model (model, code, results).
2. Related work section.
3. Code quality, experiments, visualizations.
4. Missing parts of the paper (introduction, conclusion, methodology fixes, figures).
5. Review of the paper.
