# Lunar X-view — dual-encoder starter

Scaffold for **method 1**: dual-encoder panorama↔map-tile retrieval (TransGeo-style), sized for a **16 GB T4** / Kaggle workflow.

## Pipeline

```text
Zenodo dump (56 GB)
    └─ preprocess → compact cache (tiles + resized panos)
         └─ train dual encoder (InfoNCE, geographic val)
              └─ retrieve top-K tile centres on test
                   └─ submissions/submission.json  (Kelvins format)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# download + unzip Zenodo data into data/raw/  (train/, test/)
```

Expected raw layout:

```text
data/raw/
  train/map/  train/panoramas/  train/labels.csv
  test/map/   test/panoramas/
```

## Commands

```bash
# 1) Build cache (do this once; upload cache/ to Kaggle, not the raw dump)
python scripts/preprocess_cache.py --set data.root=data/raw

# 2) Train (AMP + DeiT-S, geographic holdout)
python scripts/train.py

# 3) Predict test + write Kelvins JSON
python scripts/predict.py --region test
```

Overrides:

```bash
python scripts/train.py --set train.batch_size=24 train.epochs=20 \
  model.backbone=deit_small_patch16_224
```

## Design notes

| Piece | Choice |
|---|---|
| Encoders | Two non-shared `timm` backbones (default DeiT-S) + MLP projection |
| Loss | Symmetric InfoNCE; batch index `i` = positive pair |
| Positives | Map tile whose centre is nearest to the GT `(x,y)` |
| Val split | Contiguous geographic band (not i.i.d.) to mimic train→test |
| Augment | Gamma / contrast / horizontal lighting ramp |
| Inference | Softmax-weighted average of top-K tile centres (metres) |
| Score proxy | `mean_penalty` from the Kelvins gated exponential |

**Stage B (dense heatmap refine)** is intentionally left as a hook — tile-centre retrieval is the working baseline; swap in a correlation head later without changing I/O.

## Kaggle / Colab tips

1. Preprocess on a machine with the full dump (or a large disk).
2. Upload only `data/cache/train` (+ later `test`) as a Dataset.
3. Train with `train.num_workers=2`, `train.batch_size=24–32`, AMP on.
4. Checkpoint every few epochs; free sessions die at ~12 h.

## Tests (no dataset required)

```bash
pip install pytest
pytest -q
```
