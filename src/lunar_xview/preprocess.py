"""Build a compact tile + panorama cache for dual-encoder training."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from lunar_xview.coords import load_map_coordinates
from lunar_xview.dataset import build_pairs_dataframe
from lunar_xview.labels import load_labels
from lunar_xview.paths import labels_path, panoramas_dir, resolve_map_paths
from lunar_xview.tiling import build_tile_index, extract_tile, save_tile_index


def preprocess_region(
    root: str | Path,
    region: str,
    cache_dir: str | Path,
    tile_size: int = 256,
    stride: int = 128,
    pano_size: tuple[int, int] = (384, 768),
    map_filename: str | None = None,
    metadata_filename: str | None = None,
    labels_filename: str = "labels.csv",
    copy_full_res_panos: bool = False,
) -> Path:
    """Tile the map and write resized panoramas + pair index.

    The cache is what you upload to Kaggle / Colab — much smaller than 56 GB.
    """
    root = Path(root)
    cache_dir = Path(cache_dir)
    region_cache = cache_dir / region
    tiles_dir = region_cache / "tiles"
    panos_out = region_cache / "panoramas"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    panos_out.mkdir(parents=True, exist_ok=True)

    map_path, meta_path = resolve_map_paths(root, region, map_filename, metadata_filename)
    map_img = Image.open(map_path).convert("L")
    width, height = map_img.size

    coords = load_map_coordinates(
        region,
        metadata_path=meta_path,
        width=width,
        height=height,
    )
    tiles = build_tile_index((height, width), coords, tile_size=tile_size, stride=stride)
    save_tile_index(tiles, region_cache / "tiles.csv")

    print(f"[{region}] map={width}x{height}px → {len(tiles)} tiles "
          f"(size={tile_size}, stride={stride})")

    for tile in tqdm(tiles, desc=f"{region} tiles"):
        patch = extract_tile(map_img, tile)
        Image.fromarray(patch).save(tiles_dir / f"{tile.tile_id:06d}.png")

    # Save a downscaled overview for sanity checks
    overview = map_img.copy()
    overview.thumbnail((2048, 2048))
    overview.save(region_cache / "map_overview.png")

    meta_out = {
        "region": region,
        "map_path": str(map_path),
        "metadata_path": str(meta_path) if meta_path else None,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "stride": stride,
        "pano_size": list(pano_size),
        "coords": {
            "x0": coords.x0,
            "y0": coords.y0,
            "gsd": coords.gsd,
            "x_sign": coords.x_sign,
            "y_sign": coords.y_sign,
        },
        "num_tiles": len(tiles),
    }
    (region_cache / "cache_meta.json").write_text(json.dumps(meta_out, indent=2))

    pano_src = panoramas_dir(root, region)
    pano_files = sorted(pano_src.glob("*.png")) + sorted(pano_src.glob("*.PNG"))
    print(f"[{region}] resizing {len(pano_files)} panoramas → {pano_size}")
    for path in tqdm(pano_files, desc=f"{region} panos"):
        img = Image.open(path).convert("L")
        resized = img.resize((pano_size[1], pano_size[0]), Image.BILINEAR)
        resized.save(panos_out / path.name)
        if copy_full_res_panos:
            # Optional: keep originals elsewhere — skipped by default (huge).
            pass

    if region == "train":
        lab = load_labels(labels_path(root, region, labels_filename))
        pairs = build_pairs_dataframe(lab, tiles)
        pairs.to_csv(region_cache / "pairs.csv", index=False)
        # Keep a copy of labels for eval
        lab.to_csv(region_cache / "labels.csv", index=False)
        print(f"[{region}] wrote {len(pairs)} panorama→tile pairs")
    else:
        # Test: ids only, for inference / submission
        ids = [p.name for p in pano_files]
        Path(region_cache / "pano_ids.txt").write_text("\n".join(ids) + "\n")
        print(f"[{region}] wrote {len(ids)} panorama ids (no labels)")

    return region_cache


def clear_cache(cache_dir: str | Path, region: str | None = None) -> None:
    cache_dir = Path(cache_dir)
    target = cache_dir / region if region else cache_dir
    if target.exists():
        shutil.rmtree(target)
