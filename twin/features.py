"""The single feature builder shared by training and inference. Purely per-cell: no operation here mixes grid cells."""
from __future__ import annotations

import torch

N_FEATURES = 3 * 6 + 2 + 2 + 1 + 6   # history anomalies, static, target-day sin/cos, sin(lat), target-day climatology


def build_features(hist_anom: torch.Tensor, static: torch.Tensor, doy_sc: torch.Tensor,
                   clim_next: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
    """hist_anom [B,3,6,H,W] (oldest first, model space), static [B,2,H,W], doy_sc [B,2] of the TARGET day,
    clim_next [B,6,H,W] (model space), lat [H] degrees -> [B, 29, H, W]."""
    B, _, _, H, W = hist_anom.shape
    sc = doy_sc[:, :, None, None].expand(B, 2, H, W)
    slat = torch.sin(torch.deg2rad(lat)).to(hist_anom)[None, None, :, None].expand(B, 1, H, W)
    return torch.cat([hist_anom.reshape(B, 18, H, W), static, sc, slat, clim_next], dim=1)
