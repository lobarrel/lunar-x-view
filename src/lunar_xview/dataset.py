"""PyTorch datasets over the compact training cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from lunar_xview.labels import geographic_split, load_labels
from lunar_xview.tiling import load_tile_index, nearest_tile_id
from lunar_xview.transforms import PanoTransform, TileTransform, load_gray


class CachedPairDataset(Dataset):
    """Panorama ↔ positive map-tile pairs for contrastive training."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str = "train",
        pano_size: tuple[int, int] = (384, 768),
        map_size: tuple[int, int] = (256, 256),
        grayscale_to_rgb: bool = True,
        val_fraction: float = 0.15,
        seed: int = 42,
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.train_mode = split == "train"

        index_path = self.cache_dir / "pairs.csv"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Missing {index_path}. Run preprocess first "
                "(scripts/preprocess_cache.py)."
            )
        pairs = pd.read_csv(index_path)
        labels = pairs[["id", "x", "y"]].drop_duplicates("id")
        train_ids, val_ids = geographic_split(labels, val_fraction, seed)
        keep = set(train_ids["id"] if self.train_mode else val_ids["id"])
        self.pairs = pairs[pairs["id"].isin(keep)].reset_index(drop=True)

        self.tiles = load_tile_index(self.cache_dir / "tiles.csv")
        self.pano_tf = PanoTransform(pano_size, train=self.train_mode, grayscale_to_rgb=grayscale_to_rgb)
        self.tile_tf = TileTransform(map_size, train=self.train_mode, grayscale_to_rgb=grayscale_to_rgb)

        self.pano_dir = self.cache_dir / "panoramas"
        self.tile_dir = self.cache_dir / "tiles"

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        row = self.pairs.iloc[idx]
        pano = load_gray(self.pano_dir / row["id"])
        tile = load_gray(self.tile_dir / f"{int(row['tile_id']):06d}.png")
        return {
            "pano": self.pano_tf(pano),
            "tile": self.tile_tf(tile),
            "tile_id": int(row["tile_id"]),
            "id": row["id"],
            "x": float(row["x"]),
            "y": float(row["y"]),
        }


class PanoramaDataset(Dataset):
    """All panoramas for a region (train labels optional)."""

    def __init__(
        self,
        pano_dir: str | Path,
        pano_size: tuple[int, int] = (384, 768),
        grayscale_to_rgb: bool = True,
        labels_csv: str | Path | None = None,
        ids: list[str] | None = None,
    ):
        self.pano_dir = Path(pano_dir)
        files = sorted(self.pano_dir.glob("*.png")) + sorted(self.pano_dir.glob("*.PNG"))
        self.files = files
        if ids is not None:
            want = set(ids)
            self.files = [p for p in self.files if p.name in want]
        self.tf = PanoTransform(pano_size, train=False, grayscale_to_rgb=grayscale_to_rgb)
        self.labels = None
        if labels_csv is not None:
            lab = load_labels(labels_csv).set_index("id")
            self.labels = lab

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        img = load_gray(path)
        item = {"pano": self.tf(img), "id": path.name}
        if self.labels is not None and path.name in self.labels.index:
            item["x"] = float(self.labels.loc[path.name, "x"])
            item["y"] = float(self.labels.loc[path.name, "y"])
        return item


class TileDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        map_size: tuple[int, int] = (256, 256),
        grayscale_to_rgb: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.tiles = load_tile_index(self.cache_dir / "tiles.csv")
        self.tile_dir = self.cache_dir / "tiles"
        self.tf = TileTransform(map_size, train=False, grayscale_to_rgb=grayscale_to_rgb)

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> dict:
        tile = self.tiles[idx]
        img = load_gray(self.tile_dir / f"{tile.tile_id:06d}.png")
        return {
            "tile": self.tf(img),
            "tile_id": tile.tile_id,
            "cx": tile.cx,
            "cy": tile.cy,
            "cu": tile.cu,
            "cv": tile.cv,
        }


def build_pairs_dataframe(
    labels: pd.DataFrame,
    tiles,
) -> pd.DataFrame:
    rows = []
    for row in labels.itertuples(index=False):
        tid = nearest_tile_id(tiles, float(row.x), float(row.y))
        rows.append({"id": row.id, "x": float(row.x), "y": float(row.y), "tile_id": tid})
    return pd.DataFrame(rows)
