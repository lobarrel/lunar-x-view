"""Dataset path helpers for the Zenodo Lunar X-view layout."""

from __future__ import annotations

from pathlib import Path


def region_dir(root: str | Path, region: str) -> Path:
    path = Path(root) / region
    if not path.is_dir():
        raise FileNotFoundError(
            f"Expected region folder at {path}. "
            "Unzip the Zenodo dump so it contains train/ and test/."
        )
    return path


def find_first(directory: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    return None


def resolve_map_paths(
    root: str | Path,
    region: str,
    map_filename: str | None = None,
    metadata_filename: str | None = None,
) -> tuple[Path, Path | None]:
    """Return (map_png, metadata_json_or_None)."""
    base = region_dir(root, region)
    map_dir = base / "map"
    if not map_dir.is_dir():
        # Some dumps may place the map directly under region/
        map_dir = base

    if map_filename:
        map_path = map_dir / map_filename
    else:
        map_path = find_first(map_dir, ["*.png", "*.PNG", "*.tif", "*.tiff"])
    if map_path is None or not map_path.is_file():
        raise FileNotFoundError(f"No map image found under {map_dir}")

    if metadata_filename:
        meta_path = map_dir / metadata_filename
    else:
        meta_path = find_first(
            map_dir,
            ["*metadata*.json", "*meta*.json", "*.json"],
        )
    if meta_path is not None and not meta_path.is_file():
        meta_path = None
    return map_path, meta_path


def panoramas_dir(root: str | Path, region: str) -> Path:
    path = region_dir(root, region) / "panoramas"
    if not path.is_dir():
        raise FileNotFoundError(f"Missing panoramas directory: {path}")
    return path


def labels_path(root: str | Path, region: str, filename: str = "labels.csv") -> Path:
    path = region_dir(root, region) / filename
    if not path.is_file():
        # Also allow labels next to panoramas
        alt = region_dir(root, region) / "panoramas" / filename
        if alt.is_file():
            return alt
        raise FileNotFoundError(f"Missing labels file: {path}")
    return path
