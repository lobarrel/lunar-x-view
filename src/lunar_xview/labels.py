"""Flexible labels.csv loader for train panoramas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    lower = {c: c.strip().lower() for c in df.columns}
    inv = {v: k for k, v in lower.items()}

    id_candidates = [
        "id",
        "pano",
        "pano_id",
        "panorama",
        "panorama_id",
        "filename",
        "file",
        "name",
        "image",
    ]
    x_candidates = ["x", "easting", "lon", "longitude"]
    y_candidates = ["y", "northing", "lat", "latitude"]

    def first(cands: list[str]) -> str | None:
        for c in cands:
            if c in inv:
                return inv[c]
        return None

    id_col = first(id_candidates)
    x_col = first(x_candidates)
    y_col = first(y_candidates)
    if id_col is None or x_col is None or y_col is None:
        raise ValueError(
            f"Could not parse labels columns {list(df.columns)}. "
            "Expected an id/filename column plus x and y."
        )
    rename[id_col] = "id"
    rename[x_col] = "x"
    rename[y_col] = "y"
    out = df.rename(columns=rename)[["id", "x", "y"]].copy()
    out["id"] = out["id"].astype(str).map(_normalize_pano_id)
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)
    return out


def _normalize_pano_id(value: str) -> str:
    name = Path(str(value)).name
    if not name.lower().endswith(".png"):
        # zero-pad numeric ids like 1 -> 00001.png when possible
        stem = Path(name).stem
        if stem.isdigit():
            name = f"{int(stem):05d}.png"
        else:
            name = f"{stem}.png"
    return name


def load_labels(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    return _normalize_columns(df)


def geographic_split(
    labels: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a contiguous spatial band to mimic train→test shift."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    ordered = labels.sort_values("x").reset_index(drop=True)
    n_val = max(1, int(round(len(ordered) * val_fraction)))
    # Alternate which side is held out based on seed for a bit of variety.
    if seed % 2 == 0:
        val = ordered.iloc[-n_val:].copy()
        train = ordered.iloc[:-n_val].copy()
    else:
        val = ordered.iloc[:n_val].copy()
        train = ordered.iloc[n_val:].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)
