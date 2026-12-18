"""Pixel ↔ metric coordinate transforms for Lunar X-view maps.

Fallback formulas match the official submission rules. Prefer values from
``*_map_metadata.json`` when present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Official Kelvins transforms (u,v in pixels; x,y in metres).
# Pixel origin: top-left; u→right, v→down. Ground sample = 5 m/px.
_FALLBACK = {
    "train": {
        "x0": -3990.0,
        "y0": 9855.0,
        "gsd": 5.0,
        "x_sign": 1.0,
        "y_sign": -1.0,
    },
    "test": {
        "x0": -5310.0,
        "y0": 26980.0,
        "gsd": 5.0,
        "x_sign": 1.0,
        "y_sign": -1.0,
    },
}


@dataclass(frozen=True)
class MapCoordinates:
    """Affine map between pixel centres and metric coordinates."""

    region: str
    x0: float
    y0: float
    gsd: float = 5.0
    x_sign: float = 1.0
    y_sign: float = -1.0
    width: int | None = None
    height: int | None = None

    def pixel_to_metric(self, u: np.ndarray | float, v: np.ndarray | float):
        """Convert pixel coords (u,v) to metres (x,y). Uses pixel centres."""
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        x = self.x0 + self.x_sign * self.gsd * (u_arr + 0.5)
        y = self.y0 + self.y_sign * self.gsd * (v_arr + 0.5)
        return x, y

    def metric_to_pixel(self, x: np.ndarray | float, y: np.ndarray | float):
        """Convert metres (x,y) to continuous pixel coords (u,v)."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        u = (x_arr - self.x0) / (self.x_sign * self.gsd) - 0.5
        v = (y_arr - self.y0) / (self.y_sign * self.gsd) - 0.5
        return u, v

    def clamp_pixel(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.width is None or self.height is None:
            return u, v
        u = np.clip(u, 0, self.width - 1)
        v = np.clip(v, 0, self.height - 1)
        return u, v


def _pick(meta: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in meta and meta[key] is not None:
            return meta[key]
    return default


def load_map_coordinates(
    region: str,
    metadata_path: str | Path | None = None,
    width: int | None = None,
    height: int | None = None,
) -> MapCoordinates:
    """Build transforms from metadata JSON, falling back to official formulas."""
    region = region.lower()
    if region not in _FALLBACK:
        raise ValueError(f"Unknown region '{region}', expected train|test")

    fb = _FALLBACK[region]
    x0, y0, gsd = fb["x0"], fb["y0"], fb["gsd"]
    x_sign, y_sign = fb["x_sign"], fb["y_sign"]

    if metadata_path is not None:
        path = Path(metadata_path)
        if path.is_file():
            meta = json.loads(path.read_text())
            # Be permissive: organizers may nest or rename fields.
            nested = meta.get("coordinates") or meta.get("transform") or meta
            x0 = float(_pick(nested, "x0", "origin_x", "x_origin", default=x0))
            y0 = float(_pick(nested, "y0", "origin_y", "y_origin", default=y0))
            gsd = float(_pick(nested, "gsd", "resolution", "meters_per_pixel", default=gsd))
            x_sign = float(_pick(nested, "x_sign", "x_direction", default=x_sign))
            y_sign = float(_pick(nested, "y_sign", "y_direction", default=y_sign))
            width = _pick(meta, "width", "map_width", default=width)
            height = _pick(meta, "height", "map_height", default=height)
            if width is not None:
                width = int(width)
            if height is not None:
                height = int(height)

    return MapCoordinates(
        region=region,
        x0=x0,
        y0=y0,
        gsd=gsd,
        x_sign=x_sign,
        y_sign=y_sign,
        width=width,
        height=height,
    )


def scoring_penalty(distance_m: np.ndarray | float, beta: float | None = None) -> np.ndarray:
    """Kelvins gated-exponential localization penalty (lower is better)."""
    d = np.asarray(distance_m, dtype=np.float64)
    if beta is None:
        beta = np.log(100.0) / 160.0
    out = np.ones_like(d)
    good = d <= 5.0
    mid = (d > 5.0) & (d < 100.0)
    out[good] = 0.0
    denom = 1.0 - np.exp(-beta * (100.0 - 5.0))
    out[mid] = (1.0 - np.exp(-beta * (d[mid] - 5.0))) / denom
    return out
