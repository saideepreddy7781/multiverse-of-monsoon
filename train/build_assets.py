"""Build the small inference assets from the training data.

    python -m train.build_assets --nc data/india_climate_train.nc

Writes twin/assets/{stats.json, norm.json, static.npy, clim.npy, damp.npy}.
clim.npy holds ONE smoothed year (365 days), not an archive.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from twin.constants import ASSET_DIR, MAX_STEPS, TP
from train.data import Dataset, load_dataset


def climatology(ds: Dataset, mask: np.ndarray, half_window: int = 7) -> np.ndarray:
    """Day-of-year mean over the masked days, then a circular (2*half_window+1)-day running mean."""
    raw = np.zeros((365,) + ds.X.shape[1:], "f8")
    for d in range(1, 366):
        sel = mask & (ds.doy == d)
        raw[d - 1] = ds.X[sel].mean(0)
    k = 2 * half_window + 1
    padded = np.concatenate([raw[-half_window:], raw, raw[:half_window]])
    csum = np.cumsum(np.concatenate([np.zeros((1,) + raw.shape[1:]), padded]), axis=0)
    out = (csum[k:] - csum[:-k]) / k
    out[:, TP] = np.maximum(out[:, TP], 0.0)
    return out.astype("f4")


def damping(ds: Dataset, clim: np.ndarray, mask: np.ndarray, max_lead: int = MAX_STEPS) -> np.ndarray:
    """Per-cell least-squares anomaly decay alpha_k = <a_t a_t+k> / <a_t^2>, clipped to [0, 1]."""
    A = ds.X - clim[ds.doy - 1]
    idx = np.where(mask)[0]
    out = np.zeros((max_lead,) + ds.X.shape[1:], "f4")
    for k in range(1, max_lead + 1):
        i = idx[(idx + k < len(ds.X))]
        i = i[mask[i + k]]
        a0, a1 = A[i].astype("f8"), A[i + k].astype("f8")
        out[k - 1] = np.clip((a0 * a1).sum(0) / np.maximum((a0 * a0).sum(0), 1e-12), 0.0, 1.0)
    return out


def model_norm(ds: Dataset, stats: dict) -> dict:
    mean = list(map(float, stats["mean"])); std = list(map(float, stats["std"]))
    lt = np.log1p(np.maximum(ds.X[:, TP], 0.0))
    mean[TP], std[TP] = float(lt.mean()), float(lt.std())
    return {"mean": mean, "std": std, "note": "model space; channel 1 is log1p(tp)"}


def build(nc: Path, stats_path: Path, out: Path = ASSET_DIR, fit_years_max: int = 2019) -> None:
    ds = load_dataset(nc)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(stats_path, out / "stats.json")
    stats = json.loads(Path(stats_path).read_text())
    (out / "norm.json").write_text(json.dumps(model_norm(ds, stats), indent=1))
    static = ds.static.copy(); static[1] = static[1] / 1000.0
    np.save(out / "static.npy", static.astype("f4"))
    all_years = np.ones(len(ds.X), bool)
    clim = climatology(ds, all_years)
    np.save(out / "clim.npy", clim)
    fit = ds.year <= fit_years_max
    np.save(out / "damp.npy", damping(ds, climatology(ds, fit), fit))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", type=Path, default=Path("data/india_climate_train.nc"))
    ap.add_argument("--stats", type=Path, default=Path("data/stats.json"))
    a = ap.parse_args()
    build(a.nc, a.stats)
