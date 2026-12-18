"""Asymmetric dual-encoder for panorama ↔ map-tile retrieval."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderBranch(nn.Module):
    def __init__(
        self,
        backbone: str = "deit_small_patch16_224",
        pretrained: bool = True,
        embed_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Panoramas/tiles are not 224²; enable dynamic size for ViT-family models.
        kwargs = {
            "pretrained": pretrained,
            "num_classes": 0,
        }
        name = backbone.lower()
        if any(k in name for k in ("vit", "deit", "beit", "eva")):
            kwargs["dynamic_img_size"] = True
            kwargs["global_pool"] = "token"
        else:
            kwargs["global_pool"] = "avg"
        self.backbone = timm.create_model(backbone, **kwargs)
        feat_dim = self.backbone.num_features
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        z = self.proj(feats)
        return F.normalize(z, dim=-1)


class DualEncoder(nn.Module):
    """Two non-shared encoders: ground panoramas and nadir map tiles."""

    def __init__(
        self,
        backbone: str = "deit_small_patch16_224",
        pretrained: bool = True,
        embed_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.ground = EncoderBranch(backbone, pretrained, embed_dim, dropout)
        self.map = EncoderBranch(backbone, pretrained, embed_dim, dropout)
        self.embed_dim = embed_dim

    def encode_ground(self, panos: torch.Tensor) -> torch.Tensor:
        return self.ground(panos)

    def encode_map(self, tiles: torch.Tensor) -> torch.Tensor:
        return self.map(tiles)

    def forward(self, panos: torch.Tensor, tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_ground(panos), self.encode_map(tiles)


def info_nce_loss(
    z_g: torch.Tensor,
    z_m: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE assuming index i is the positive pair.

    In a batch, panorama i matches tile i (positive tile centre nearest GT).
    """
    logits = z_g @ z_m.t() / temperature
    labels = torch.arange(z_g.size(0), device=z_g.device)
    loss_g2m = F.cross_entropy(logits, labels)
    loss_m2g = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_g2m + loss_m2g)


def recall_at_k(z_g: torch.Tensor, z_m: torch.Tensor, k: int = 1) -> float:
    """In-batch retrieval recall (diagnostic only)."""
    sims = z_g @ z_m.t()
    topk = sims.topk(k, dim=1).indices
    labels = torch.arange(z_g.size(0), device=z_g.device).unsqueeze(1)
    hits = (topk == labels).any(dim=1).float().mean().item()
    return float(hits)
