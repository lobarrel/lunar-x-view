"""Forward/loss smoke test (downloads DeiT weights on first run if networked)."""

from __future__ import annotations

import torch

from lunar_xview.models.dual_encoder import DualEncoder, info_nce_loss


def test_dual_encoder_forward_and_loss():
    model = DualEncoder(
        backbone="deit_small_patch16_224",
        pretrained=False,
        embed_dim=128,
    )
    model.eval()
    panos = torch.randn(4, 3, 192, 384)
    tiles = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        z_g, z_m = model(panos, tiles)
    assert z_g.shape == (4, 128)
    assert z_m.shape == (4, 128)
    loss = info_nce_loss(z_g, z_m, temperature=0.07)
    assert torch.isfinite(loss)
