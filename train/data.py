"""Training-time data access (xarray/netCDF). Never imported by the server."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    X: np.ndarray       # [T, 6, 32, 36] float32, physical units
    doy: np.ndarray     # [T] int, 1..365 (day 366 folded onto 365)
    year: np.ndarray    # [T] int
    static: np.ndarray  # [2, 32, 36] float32 (land_sea_mask, orography_m)


def load_dataset(nc_path: str | Path) -> Dataset:
    import xarray as xr
    with xr.open_dataset(nc_path) as ds:
        X = ds["data"].values.astype("f4")
        doy = np.minimum(ds["time"].dt.dayofyear.values.astype(int), 365)
        year = ds["time"].dt.year.values.astype(int)
        static = ds["static"].values.astype("f4")
    return Dataset(X=X, doy=doy, year=year, static=static)


def split_starts(ds: Dataset, years: set[int], horizon: int) -> np.ndarray:
    """Indices i of the LAST input day such that days i-2 .. i+horizon all fall inside `years`."""
    ok = np.isin(ds.year, list(years))
    T = len(ds.X)
    return np.array([i for i in range(2, T - horizon) if ok[i - 2:i + horizon + 1].all()], dtype=int)


class RolloutDataset:
    """Model-space anomaly windows for multi-step rollout training (torch Dataset protocol)."""

    def __init__(self, ds: Dataset, starts: np.ndarray, horizon: int, clim: np.ndarray, norm):
        import torch
        from twin.transforms import day_index, doy_sc_after, to_model
        self.torch, self.starts, self.horizon = torch, np.asarray(starts, int), int(horizon)
        need = sorted({d for i in self.starts for d in range(i - 2, i + horizon + 1)})
        self.Z = {}  # day index -> model-space state (only the days we need)
        Zall = to_model(ds.X[need], norm)
        for j, d in enumerate(need):
            self.Z[d] = Zall[j]
        self.Zc = to_model(clim, norm)                     # [365,6,H,W] model-space climatology
        self.doy, self.X_tp = ds.doy, ds.X[:, 1]
        self.static = torch.from_numpy(ds.static.copy()); self.static[1] /= 1000.0
        self._day_index, self._doy_sc_after = day_index, doy_sc_after

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, n: int) -> dict:
        t = self.torch; i = int(self.starts[n]); d0 = int(self.doy[i]); H = self.horizon
        hist = np.stack([self.Z[i + k] - self.Zc[self._day_index(d0, k)] for k in (-2, -1, 0)])
        cl = np.stack([self.Zc[self._day_index(d0, k)] for k in range(1, H + 1)])
        tgt = np.stack([self.Z[i + k] for k in range(1, H + 1)]) - cl
        sc = np.array([self._doy_sc_after(d0, k) for k in range(1, H + 1)], "f4")
        heavy = (self.X_tp[i + 1:i + 1 + H] > 10.0).astype("f4")[:, None]
        return {"hist_anom": t.from_numpy(hist.astype("f4")), "static": self.static, "doy_sc_seq": t.from_numpy(sc),
                "clim_seq": t.from_numpy(cl.astype("f4")), "target_anom": t.from_numpy(tgt.astype("f4")),
                "target_heavy": t.from_numpy(heavy)}
