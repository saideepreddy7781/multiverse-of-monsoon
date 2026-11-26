"""Train TwinNet with an autoregressive rollout curriculum.

    python -m train.train --years 2005-2019 --val-years 2020-2021 --out runs/val/twin.pt          # model selection
    python -m train.train --years 2005-2021 --val-years 2020-2021 --epochs N --no-select --out twin/assets/twin.pt  # final fit

Loss per rollout step: latitude-weighted MSE on next-day anomalies (model space) + 0.3 * BCE of the heavy-rain head.
The model's own predictions are fed back (no teacher forcing beyond step 1), which is what keeps long rollouts stable.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from twin.constants import ASSET_DIR, LAT, load_norm
from twin.features import N_FEATURES, build_features
from twin.model import TwinNet
from train.data import RolloutDataset, load_dataset, split_starts


@dataclass
class TrainCfg:
    nc: Path = Path("data/india_climate_train.nc")
    years: set = field(default_factory=lambda: set(range(2005, 2020)))
    val_years: set = field(default_factory=lambda: {2020, 2021})
    epochs: int = 24
    max_horizon: int = 8
    width: int = 64
    n_blocks: int = 3
    lr: float = 1e-3
    batch: int = 32
    seed: int = 0
    out: Path = Path("runs/val/twin.pt")
    device: str = "auto"
    select_best: bool = True
    max_batches: int = 0          # >0 caps batches per epoch (smoke tests)
    # Defaults = the recipe of the SHIPPED checkpoint (twin/assets/twin.pt, "v1a" in eval/RESULTS.md).
    noise: float = 0.05           # input noise, model-space units (robustness to its own imperfect rollouts)
    shock_prob: float = 0.10      # share of samples given a random local box perturbation on the last input day
    judge_loss: bool = False      # weight error per (lead, channel) by 1/best-reference error, select on that metric.
                                  # Tried as "v1b" (with noise=0, shock_prob=0): held-out 57.9 vs 59.3/70 -> not shipped.
    bce_weight: float = 0.3
    pos_weight: float = 4.0


def horizon_for(epoch: int, cfg: TrainCfg) -> int:
    f = epoch / max(cfg.epochs, 1)
    h = 1 if f < 0.15 else 2 if f < 0.30 else 4 if f < 0.50 else cfg.max_horizon
    return min(h, cfg.max_horizon)


def lead_weights(h: int) -> torch.Tensor:
    return torch.tensor([2.0 if k in (1, 4, 8) else 1.0 for k in range(1, h + 1)])


def reference_weights(rds: RolloutDataset, lat_w: torch.Tensor, n: int = 2048, seed: int = 0) -> torch.Tensor:
    """[H, 6] weights 1 / ref_k,c^2 where ref is the better of persistence and climatology (lat-weighted MSE, model space),
    normalised to mean 1. Turns the loss into the judge's metric: per-channel error RELATIVE to the best reference."""
    idx = np.random.default_rng(seed).choice(len(rds), size=min(n, len(rds)), replace=False)
    b = rds.batch(idx)
    tgt, last = b["target_anom"], b["hist_anom"][:, -1:]
    pers = ((tgt - last) ** 2 * lat_w[:, None]).mean(dim=(0, 3, 4))      # [H, 6]
    clim = (tgt ** 2 * lat_w[:, None]).mean(dim=(0, 3, 4))
    w = 1.0 / torch.minimum(pers, clim).clamp_min(1e-6)
    return w / w.mean()


def random_box_shock(hist: torch.Tensor, prob: float, gen: torch.Generator) -> torch.Tensor:
    """Add a random localised box perturbation to the last input day of some samples (shock-test-like inputs)."""
    B, _, C, H, W = hist.shape
    hist = hist.clone()
    for b in range(B):
        if torch.rand(1, generator=gen).item() >= prob:
            continue
        sh, sw = (int(torch.randint(6, 13, (1,), generator=gen)) for _ in range(2))
        i0, j0 = int(torch.randint(0, H - sh + 1, (1,), generator=gen)), int(torch.randint(0, W - sw + 1, (1,), generator=gen))
        amp = torch.randn(C, generator=gen) * 0.3 * (torch.rand(C, generator=gen) < 0.5)
        hist[b, -1, :, i0:i0 + sh, j0:j0 + sw] += amp[:, None, None].to(hist)
    return hist


def rollout_loss(net, batch: dict, h: int, lat: torch.Tensor, lat_w: torch.Tensor, cfg: TrainCfg,
                 gen: torch.Generator | None = None, train: bool = True, ref_w: torch.Tensor | None = None):
    hist = batch["hist_anom"]
    if train:
        hist = random_box_shock(hist, cfg.shock_prob, gen) if cfg.shock_prob > 0 else hist
        hist = hist + cfg.noise * torch.randn_like(hist)
    pw = torch.tensor(cfg.pos_weight, device=hist.device)
    wk = lead_weights(h).to(hist.device)
    total, sq = 0.0, []
    for k in range(h):
        feats = build_features(hist, batch["static"], batch["doy_sc_seq"][:, k], batch["clim_seq"][:, k], lat)
        delta, logit = net(feats)
        nxt = hist[:, -1] + delta
        err = (nxt - batch["target_anom"][:, k]) ** 2 * lat_w
        werr = err * ref_w[k][None, :, None, None] if ref_w is not None else err
        bce = F.binary_cross_entropy_with_logits(logit, batch["target_heavy"][:, k], pos_weight=pw)
        total = total + wk[k] * (werr.mean() + cfg.bce_weight * bce)
        sq.append(err.mean(dim=(0, 2, 3)).detach())
        hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
    return total / wk.sum(), torch.stack(sq)  # sq: [h, 6] lat-weighted (unweighted-by-ref) MSE per lead and channel


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def _batches(rds: RolloutDataset, idx: np.ndarray, bs: int, dev):
    for s in range(0, len(idx), bs):
        yield rds.batch(idx[s:s + bs])


def train_model(cfg: TrainCfg) -> dict:
    torch.manual_seed(cfg.seed); rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    dev = _device(cfg.device)
    ds = load_dataset(cfg.nc); clim = np.load(ASSET_DIR / "clim.npy"); norm = load_norm()
    tr = RolloutDataset(ds, split_starts(ds, set(cfg.years), cfg.max_horizon), cfg.max_horizon, clim, norm)
    va = RolloutDataset(ds, split_starts(ds, set(cfg.val_years), 8), 8, clim, norm)
    tr.to_device(ds, norm, dev); va.to_device(ds, norm, dev)
    lat = torch.tensor(LAT, dtype=torch.float32, device=dev)
    w = torch.cos(torch.deg2rad(lat)); lat_w = (w / w.mean())[None, None, :, None]
    ref_w = reference_weights(tr, lat_w) if cfg.judge_loss else None
    ref_w_val = reference_weights(va, lat_w)
    net = TwinNet(N_FEATURES, cfg.width, cfg.n_blocks).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    nb = math.ceil(len(tr) / cfg.batch); nb = min(nb, cfg.max_batches) if cfg.max_batches else nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * nb, pct_start=0.05)
    hist = {"train_loss": [], "val_rmse": [], "val_rmse_lead_ch": []}
    best = math.inf
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(cfg.epochs):
        h = horizon_for(ep, cfg); net.train(); t0 = time.time(); losses = []
        order = rng.permutation(len(tr))[: nb * cfg.batch]
        for batch in _batches(tr, order, cfg.batch, dev):
            batch = {k: (v[:, :h] if k in ("doy_sc_seq", "clim_seq", "target_anom", "target_heavy") else v) for k, v in batch.items()}
            loss, _ = rollout_loss(net, batch, h, lat, lat_w, cfg, gen, train=True, ref_w=ref_w[:h] if ref_w is not None else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); losses.append(float(loss.detach()))
        net.eval(); sq_all = []
        vidx = np.arange(len(va))[:: max(1, len(va) // 256)]
        with torch.no_grad():
            for batch in _batches(va, vidx, 64, dev):
                sq_all.append(rollout_loss(net, batch, 8, lat, lat_w, cfg, train=False)[1].cpu())
        mse = torch.stack(sq_all).mean(0)                   # [8, 6]
        lead_ch = mse.sqrt()
        rel = (mse * ref_w_val.cpu()).sqrt()                # error relative to the best reference (judge-aligned)
        vr = float(rel[[0, 3, 7]].mean()) if cfg.judge_loss else float(lead_ch.mean())
        hist["train_loss"].append(float(np.mean(losses))); hist["val_rmse"].append(vr); hist["val_rmse_lead_ch"].append(lead_ch.tolist())
        print(f"epoch {ep:3d} h={h} loss {hist['train_loss'][-1]:.4f} val_rmse {vr:.4f} "
              f"lead1 {lead_ch[0].mean():.3f} lead4 {lead_ch[3].mean():.3f} lead8 {lead_ch[7].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
        is_last = ep == cfg.epochs - 1
        if (cfg.select_best and h == cfg.max_horizon and vr < best) or (not cfg.select_best and is_last) or (cfg.select_best and is_last and best == math.inf):
            best = min(best, vr)
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                        "meta": {"in_ch": N_FEATURES, "width": cfg.width, "n_blocks": cfg.n_blocks},
                        "train": {"epoch": ep, "val_rmse": vr, "years": sorted(cfg.years)}}, cfg.out)
    return hist


def _years(s: str) -> set[int]:
    a, _, b = s.partition("-")
    return set(range(int(a), int(b or a) + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", type=Path, default=TrainCfg.nc)
    ap.add_argument("--years", default="2005-2019"); ap.add_argument("--val-years", default="2020-2021")
    ap.add_argument("--epochs", type=int, default=TrainCfg.epochs); ap.add_argument("--width", type=int, default=TrainCfg.width)
    ap.add_argument("--n-blocks", type=int, default=3); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-horizon", type=int, default=8); ap.add_argument("--no-select", action="store_true")
    ap.add_argument("--out", type=Path, default=TrainCfg.out); ap.add_argument("--device", default="auto")
    ap.add_argument("--bce-weight", type=float, default=0.3)
    ap.add_argument("--shock-prob", type=float, default=TrainCfg.shock_prob)
    ap.add_argument("--noise", type=float, default=TrainCfg.noise)
    ap.add_argument("--judge-loss", action="store_true")
    a = ap.parse_args()
    train_model(TrainCfg(nc=a.nc, years=_years(a.years), val_years=_years(a.val_years), epochs=a.epochs, width=a.width,
                         n_blocks=a.n_blocks, lr=a.lr, max_horizon=a.max_horizon, select_best=not a.no_select, out=a.out,
                         device=a.device, bce_weight=a.bce_weight, shock_prob=a.shock_prob, noise=a.noise, judge_loss=a.judge_loss))
