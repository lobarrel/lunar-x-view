#!/usr/bin/env python3
"""Train the dual encoder on the train cache (geographic val holdout).

Example (T4 / Kaggle):
  python scripts/train.py --config configs/default.yaml \\
      --set train.batch_size=24 train.num_workers=2
"""

from lunar_xview.cli import train

if __name__ == "__main__":
    train()
