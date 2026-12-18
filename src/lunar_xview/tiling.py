"""Sliding-window map tiling with metric tile centres."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lunar_xview.coords import MapCoordinates


@dataclass(frozen=True)
class TileSpec:
    tile_id: int
    u0: int
    v0: int
    u1: int
    v1: int
    cu: float
    cv: float
    cx: float
    cy: float


def iter_tile_windows(
    height: int,
    width: int,
    tile_size: int,
    stride: int,
) -> list[tuple[int, int, int, int]]:
    """Return (u0, v0, u1, v1) windows covering the map.

    Includes a flush-right / flush-bottom tile so the map edge is covered even
    when dimensions are not divisible by stride.
    """
    if tile_size <= 0 or stride <= 0:
        raise ValueError("tile_size and stride must be positive")
    if tile_size > width or tile_size > height:
        raise ValueError(
            f"tile_size={tile_size} exceeds map size {(height, width)}; "
            "reduce tile_size or pad the map first."
        )

    us = list(range(0, width - tile_size + 1, stride))
    vs = list(range(0, height - tile_size + 1, stride))
    if us[-1] != width - tile_size:
        us.append(width - tile_size)
    if vs[-1] != height - tile_size:
        vs.append(height - tile_size)

    windows: list[tuple[int, int, int, int]] = []
    for v0 in vs:
        for u0 in us:
            windows.append((u0, v0, u0 + tile_size, v0 + tile_size))
    return windows


def build_tile_index(
    map_size: tuple[int, int],
    coords: MapCoordinates,
    tile_size: int = 256,
    stride: int = 128,
) -> list[TileSpec]:
    height, width = map_size
    tiles: list[TileSpec] = []
    for tid, (u0, v0, u1, v1) in enumerate(
        iter_tile_windows(height, width, tile_size, stride)
    ):
        cu = 0.5 * (u0 + u1 - 1)
        cv = 0.5 * (v0 + v1 - 1)
        cx, cy = coords.pixel_to_metric(cu, cv)
        tiles.append(
            TileSpec(
                tile_id=tid,
                u0=u0,
                v0=v0,
                u1=u1,
                v1=v1,
                cu=float(cu),
                cv=float(cv),
                cx=float(cx),
                cy=float(cy),
            )
        )
    return tiles


def extract_tile(map_img: Image.Image | np.ndarray, tile: TileSpec) -> np.ndarray:
    if isinstance(map_img, Image.Image):
        arr = np.asarray(map_img)
    else:
        arr = map_img
    patch = arr[tile.v0 : tile.v1, tile.u0 : tile.u1]
    return patch


def save_tile_index(tiles: list[TileSpec], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(t) for t in tiles]).to_csv(path, index=False)


def load_tile_index(path: str | Path) -> list[TileSpec]:
    df = pd.read_csv(path)
    tiles: list[TileSpec] = []
    for row in df.itertuples(index=False):
        tiles.append(
            TileSpec(
                tile_id=int(row.tile_id),
                u0=int(row.u0),
                v0=int(row.v0),
                u1=int(row.u1),
                v1=int(row.v1),
                cu=float(row.cu),
                cv=float(row.cv),
                cx=float(row.cx),
                cy=float(row.cy),
            )
        )
    return tiles


def nearest_tile_id(tiles: list[TileSpec], x: float, y: float) -> int:
    """Positive tile = map tile whose centre is closest to (x, y)."""
    xs = np.array([t.cx for t in tiles], dtype=np.float64)
    ys = np.array([t.cy for t in tiles], dtype=np.float64)
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    return int(np.argmin(d2))
