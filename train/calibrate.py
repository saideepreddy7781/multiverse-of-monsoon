"""Fit twin/assets/calib.json on held-out years.

    python -m train.calibrate --ckpt runs/val/twin.pt [--n 120]

Validation is honest: the engine used here gets a climatology/damping built from years <= 2019 only, the checkpoint
was trained on <= 2019, and windows come from 2020-21. beta is a per-(lead, channel) least-squares shrinkage of the
anomaly toward climatology; tau is chosen by coordinate ascent on the judge's own points (kit scoring functions).
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from monsoon_r1 import scoring as S
from monsoon_r1.contract import doy_sincos, lat_weights

from twin.calibration import apply_calibration, identity_calibration
from twin.constants import ASSET_DIR, MAX_STEPS
from twin.engine import Engine
from twin.transforms import clim_window
from train.build_assets import climatology, damping
from train.data import load_dataset
from eval.score_local import random_windows

LEADS = (1, 4, 8)


def validation_assets(ds, ckpt: Path, out: Path, calib: dict | None = None) -> Path:
    """Asset dir with <=2019 climatology/damping + the given checkpoint (+ optional calibration)."""
    out.mkdir(parents=True, exist_ok=True)
    for f in ("static.npy", "norm.json", "stats.json"):
        shutil.copy(ASSET_DIR / f, out / f)
    fit = ds.year <= 2019
    clim = climatology(ds, fit)
    np.save(out / "clim.npy", clim); np.save(out / "damp.npy", damping(ds, clim, fit))
    shutil.copy(ckpt, out / "twin.pt")
    if calib is not None:
        (out / "calib.json").write_text(json.dumps(calib))
    return out


def fit_beta(raw, clim, truth) -> list[list[float]]:
    w = lat_weights()[None, None, :, None]
    a, t = raw - clim, truth - clim                      # [N, steps, 6, H, W]
    num = (w * a * t).sum(axis=(0, 3, 4)); den = (w * a * a).sum(axis=(0, 3, 4))
    beta = np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)  # [steps, 6]
    full = np.ones((MAX_STEPS, 6)); full[: len(beta)] = beta; full[len(beta):] = beta[-1]
    return full.round(4).tolist()


def points(calib, raw, probs, clim, truth, pers, clim_ref) -> dict:
    L = [k - 1 for k in LEADS]; ss, cs = [], []
    for n in range(len(raw)):
        out = apply_calibration(raw[n], clim[n], probs[n], calib)
        ss.append(float(np.nanmean(S.skill_vs_best_ref(out[L], truth[n][L], pers[n], clim_ref[n])["ss"])))
        cs.append(S.csi_skill(S.csi(out[L, 1], truth[n][L, 1]), S.csi(pers[n][:, 1], truth[n][L, 1]), S.csi(clim_ref[n][:, 1], truth[n][L, 1])))
    return S.forecast_points(ss, cs)


def main(ckpt: Path, nc: Path, n: int, out: Path) -> dict:
    ds = load_dataset(nc)
    with tempfile.TemporaryDirectory() as tmp:
        eng = Engine(asset_dir=validation_assets(ds, ckpt, Path(tmp)), mode="net")
        wins = random_windows(ds, n, seed=1)
        steps = 10; L = [k - 1 for k in LEADS]
        raw, probs, clim, truth, pers, clim_ref = [], [], [], [], [], []
        for i in wins:
            doy = int(ds.doy[i]); r, p = eng.raw_net_rollout(ds.X[i - 2:i + 1].copy(), doy, steps)
            raw.append(r); probs.append(p); clim.append(clim_window(eng.clim, doy, steps)); truth.append(ds.X[i + 1:i + 1 + steps])
            pers.append(np.repeat(ds.X[i][None], 3, axis=0)); clim_ref.append(clim[-1][L])
        raw, probs, clim, truth = map(np.stack, (raw, probs, clim, truth))
    calib = identity_calibration(); calib["beta"] = fit_beta(raw, clim, truth)
    base = points(calib, raw, probs, clim, truth, pers, clim_ref)
    print("beta only:", {k: round(v, 3) for k, v in base.items()})
    grid = [2.0] + [round(float(x), 2) for x in np.arange(0.15, 0.96, 0.05)]
    for _ in range(2):
        for k in LEADS:
            best = None
            for tval in grid:
                c = json.loads(json.dumps(calib)); c["tau"][k - 1] = tval
                pts = points(_spread_tau(c), raw, probs, clim, truth, pers, clim_ref)["points"]
                if best is None or pts > best[0] + 1e-9:
                    best = (pts, tval)
            calib["tau"][k - 1] = best[1]
    calib = _spread_tau(calib)
    final = points(calib, raw, probs, clim, truth, pers, clim_ref)
    print("calibrated:", {k: round(v, 3) for k, v in final.items()}, "tau:", calib["tau"])
    out.write_text(json.dumps(calib, indent=1))
    return {"beta_only": base, "calibrated": final, "calib": calib}


def _spread_tau(c: dict) -> dict:
    """Unscored leads take the tau of the nearest scored lead (1, 4, 8)."""
    t = list(c["tau"]); anchors = {k: t[k - 1] for k in LEADS}
    for k in range(1, MAX_STEPS + 1):
        if k not in anchors:
            t[k - 1] = anchors[min(LEADS, key=lambda a: (abs(a - k), a))]
    return {**c, "tau": t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/val/twin.pt"))
    ap.add_argument("--nc", type=Path, default=Path("data/india_climate_train.nc"))
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", type=Path, default=ASSET_DIR / "calib.json")
    a = ap.parse_args()
    main(a.ckpt, a.nc, a.n, a.out)
