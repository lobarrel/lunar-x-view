"""Kelvins submission JSON writer + validator."""

from __future__ import annotations

import json
from pathlib import Path


def write_submission(
    predictions: dict[str, dict[str, float]],
    path: str | Path,
    expected_ids: list[str] | None = None,
) -> Path:
    """Write ``{ "00001.png": {"x": ..., "y": ...}, ... }``.

    Keys must be exact panorama filenames (with leading zeroes + .png).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cleaned: dict[str, dict[str, float]] = {}
    for key, value in predictions.items():
        name = Path(str(key)).name
        if not name.endswith(".png"):
            name = f"{name}.png"
        if "x" not in value or "y" not in value:
            raise ValueError(f"Prediction for {name} missing x/y: {value}")
        cleaned[name] = {"x": float(value["x"]), "y": float(value["y"])}

    if expected_ids is not None:
        expected = [Path(i).name for i in expected_ids]
        missing = sorted(set(expected) - set(cleaned))
        extra = sorted(set(cleaned) - set(expected))
        if missing or extra:
            raise ValueError(
                f"Submission id mismatch: missing={len(missing)} extra={len(extra)}. "
                f"Examples missing={missing[:3]} extra={extra[:3]}"
            )
        # Preserve deterministic order matching expected list
        cleaned = {k: cleaned[k] for k in expected}

    validate_submission(cleaned)
    path.write_text(json.dumps(cleaned, indent=2))
    print(f"Wrote {len(cleaned)} predictions → {path}")
    return path


def validate_submission(obj: dict) -> None:
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Submission must be a non-empty JSON object")
    seen = set()
    for key, value in obj.items():
        if key in seen:
            raise ValueError(f"Duplicate key {key}")
        seen.add(key)
        if not isinstance(key, str) or not key.endswith(".png"):
            raise ValueError(f"Invalid panorama id '{key}' (need filename.png)")
        if not isinstance(value, dict) or set(value.keys()) != {"x", "y"}:
            raise ValueError(f"Entry {key} must be an object with exactly keys x,y")
        for axis in ("x", "y"):
            if not isinstance(value[axis], (int, float)):
                raise ValueError(f"{key}.{axis} must be numeric")
            if not np_isfinite(value[axis]):
                raise ValueError(f"{key}.{axis} is not finite")


def np_isfinite(v: float) -> bool:
    return v == v and v not in (float("inf"), float("-inf"))


def load_submission(path: str | Path) -> dict[str, dict[str, float]]:
    obj = json.loads(Path(path).read_text())
    validate_submission(obj)
    return obj
