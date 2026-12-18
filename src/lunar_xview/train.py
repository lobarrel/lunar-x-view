"""Dual-encoder training loop (AMP, cosine LR, geographic val)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lunar_xview.dataset import CachedPairDataset, TileDataset
from lunar_xview.metrics import localization_report
from lunar_xview.models.dual_encoder import DualEncoder, info_nce_loss, recall_at_k


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cosine_lr(optimizer, epoch: int, epochs: int, warmup: int, base_lr: float) -> None:
    if epoch < warmup:
        scale = float(epoch + 1) / max(1, warmup)
    else:
        progress = (epoch - warmup) / max(1, epochs - warmup)
        scale = 0.5 * (1.0 + np.cos(np.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * scale


@torch.no_grad()
def encode_tiles(model: DualEncoder, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    embs, meta = [], {"tile_id": [], "cx": [], "cy": [], "cu": [], "cv": []}
    for batch in tqdm(loader, desc="encode tiles", leave=False):
        z = model.encode_map(batch["tile"].to(device))
        embs.append(z.cpu())
        for k in meta:
            meta[k].extend(batch[k].tolist() if torch.is_tensor(batch[k]) else batch[k])
    return {"emb": torch.cat(embs, dim=0), **{k: np.asarray(v) for k, v in meta.items()}}


@torch.no_grad()
def evaluate_retrieval(
    model: DualEncoder,
    cache_dir: Path,
    cfg: dict,
    device: torch.device,
) -> dict[str, float]:
    """Retrieve nearest tile centre for geographic val panoramas; report Kelvins-style metrics."""
    img_cfg = cfg["images"]
    split_cfg = cfg["split"]
    pair_ds = CachedPairDataset(
        cache_dir,
        split="val",
        pano_size=tuple(img_cfg["pano_size"]),
        map_size=tuple(img_cfg["map_size"]),
        grayscale_to_rgb=img_cfg["grayscale_to_rgb"],
        val_fraction=split_cfg["val_fraction"],
        seed=split_cfg["seed"],
    )
    if len(pair_ds) == 0:
        return {}

    tile_ds = TileDataset(
        cache_dir,
        map_size=tuple(img_cfg["map_size"]),
        grayscale_to_rgb=img_cfg["grayscale_to_rgb"],
    )
    tile_loader = DataLoader(
        tile_ds,
        batch_size=cfg["infer"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    gallery = encode_tiles(model, tile_loader, device)
    gallery_emb = gallery["emb"].to(device)

    pano_loader = DataLoader(
        pair_ds,
        batch_size=cfg["infer"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    xs, ys, xp, yp = [], [], [], []
    model.eval()
    for batch in tqdm(pano_loader, desc="val retrieve", leave=False):
        z = model.encode_ground(batch["pano"].to(device))
        sims = z @ gallery_emb.t()
        top = sims.argmax(dim=1).cpu().numpy()
        xs.extend(batch["x"].numpy().tolist())
        ys.extend(batch["y"].numpy().tolist())
        xp.extend(gallery["cx"][top].tolist())
        yp.extend(gallery["cy"][top].tolist())

    return localization_report(
        np.asarray(xs), np.asarray(ys), np.asarray(xp), np.asarray(yp)
    )


def train_dual_encoder(cfg: dict) -> Path:
    device = _device()
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    img_cfg = cfg["images"]
    split_cfg = cfg["split"]

    cache_dir = Path(data_cfg["cache_dir"]) / "train"
    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_ds = CachedPairDataset(
        cache_dir,
        split="train",
        pano_size=tuple(img_cfg["pano_size"]),
        map_size=tuple(img_cfg["map_size"]),
        grayscale_to_rgb=img_cfg["grayscale_to_rgb"],
        val_fraction=split_cfg["val_fraction"],
        seed=split_cfg["seed"],
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model = DualEncoder(
        backbone=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        embed_dim=model_cfg["embed_dim"],
        dropout=model_cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["amp"] and device.type == "cuda")

    start_epoch = 0
    best_score = float("inf")  # mean_penalty
    if train_cfg.get("resume"):
        ckpt = torch.load(train_cfg["resume"], map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_score = ckpt.get("best_score", best_score)
        print(f"Resumed from {train_cfg['resume']} at epoch {start_epoch}")

    history = []
    for epoch in range(start_epoch, train_cfg["epochs"]):
        model.train()
        _cosine_lr(optimizer, epoch, train_cfg["epochs"], train_cfg["warmup_epochs"], train_cfg["lr"])
        running = 0.0
        running_r1 = 0.0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{train_cfg['epochs']}")
        for step, batch in enumerate(pbar, start=1):
            panos = batch["pano"].to(device, non_blocking=True)
            tiles = batch["tile"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=train_cfg["amp"] and device.type == "cuda"):
                z_g, z_m = model(panos, tiles)
                loss = info_nce_loss(z_g, z_m, temperature=train_cfg["temperature"])
            scaler.scale(loss).backward()
            if train_cfg["grad_clip"]:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            running += loss.item()
            with torch.no_grad():
                running_r1 += recall_at_k(z_g.float(), z_m.float(), k=1)
            if step % train_cfg["log_every"] == 0:
                pbar.set_postfix(
                    loss=f"{running / step:.4f}",
                    r1=f"{running_r1 / step:.3f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        train_loss = running / max(1, len(train_loader))
        train_r1 = running_r1 / max(1, len(train_loader))
        val_metrics = evaluate_retrieval(model, cache_dir, cfg, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_r1": train_r1,
            "seconds": time.time() - t0,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(json.dumps(row, indent=2))
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "config": cfg,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if (epoch + 1) % train_cfg["save_every"] == 0:
            torch.save(ckpt, out_dir / f"epoch_{epoch+1:03d}.pt")

        score = val_metrics.get("mean_penalty", float("inf"))
        if score < best_score:
            best_score = score
            ckpt["best_score"] = best_score
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  ✓ new best mean_penalty={best_score:.4f}")

    return out_dir / "best.pt"
