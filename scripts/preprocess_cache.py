#!/usr/bin/env python3
"""Build compact caches from the Zenodo dump.

Example:
  python scripts/preprocess_cache.py --config configs/default.yaml \\
      --set data.root=/path/to/lunar-x-view-data
"""

from lunar_xview.cli import preprocess

if __name__ == "__main__":
    preprocess()
