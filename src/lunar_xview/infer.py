"""Retrieve map locations for panoramas and emit submission-ready predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lunar_xview.dataset import PanoramaDataset, TileDataset
from lunar_xview.models.dual_encoder import DualEncoder
from lunar_xview.submit import write_submission
from lunar_xview.train import encode_tiles


def load_model(checkpoint: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or {}
    model_cfg = cfg.get("model", {})
    model = DualEncoder(
        backbone=model_cfg.get("backbone", "deit_small_patch16_224"),
        pretrained=False,
        embed_dim=model_cfg.get("embed_dim", 512),
        dropout=model_cfg.get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def predict_region(
    cfg: dict,
    region: str = "test",
    checkpoint: str | Path | None = None,
    top_k: int | None = None,
) -> dict[str, dict[str, float]]:
    """Return {pano_id: {x, y}} using nearest retrieved tile centre.

    Stage-B dense heatmap refinement can plug in later; tile-centre retrieval
    already targets the <100 m gate when tiles are fine enough / overlapping.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint or cfg["infer"]["checkpoint"]
    model, ckpt_cfg = load_model(ckpt_path, device)
    # Prefer live cfg for paths; fall back to checkpoint hyperparams for model/images.
    img_cfg = cfg.get("images") or ckpt_cfg.get("images", {})
    infer_cfg = cfg.get("infer", {})
    data_cfg = cfg["data"]
    top_k = top_k or infer_cfg.get("top_k", 5)

    cache_dir = Path(data_cfg["cache_dir"]) / region
    if not (cache_dir / "tiles.csv").is_file():
        raise FileNotFoundError(
            f"Missing cache for region '{region}' at {cache_dir}. Run preprocess."
        )

    tile_ds = TileDataset(
        cache_dir,
        map_size=tuple(img_cfg["map_size"]),
        grayscale_to_rgb=img_cfg.get("grayscale_to_rgb", True),
    )
    tile_loader = DataLoader(
        tile_ds,
        batch_size=infer_cfg.get("batch_size", 64),
        shuffle=False,
        num_workers=cfg.get("train", {}).get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    gallery = encode_tiles(model, tile_loader, device)
    gallery_emb = gallery["emb"].to(device)

    pano_ds = PanoramaDataset(
        cache_dir / "panoramas",
        pano_size=tuple(img_cfg["pano_size"]),
        grayscale_to_rgb=img_cfg.get("grayscale_to_rgb", True),
    )
    pano_loader = DataLoader(
        pano_ds,
        batch_size=infer_cfg.get("batch_size", 64),
        shuffle=False,
        num_workers=cfg.get("train", {}).get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )

    preds: dict[str, dict[str, float]] = {}
    # Optional: average top-k tile centres weighted by softmax similarity
    for batch in tqdm(pano_loader, desc=f"predict {region}"):
        z = model.encode_ground(batch["pano"].to(device))
        sims = z @ gallery_emb.t()
        vals, idxs = sims.topk(top_k, dim=1)
        weights = torch.softmax(vals, dim=1).cpu().numpy()
        idxs = idxs.cpu().numpy()
        for i, pano_id in enumerate(batch["id"]):
            cx = gallery["cx"][idxs[i]]
            cy = gallery["cy"][idxs[i]]
            x = float(np.sum(weights[i] * cx))
            y = float(np.sum(weights[i] * cy))
            preds[pano_id] = {"x": x, "y": y}

    return preds


def predict_and_write(cfg: dict, region: str = "test") -> Path:
    preds = predict_region(cfg, region=region)
    out = Path(cfg["infer"]["output_json"])
    return write_submission(preds, out)
