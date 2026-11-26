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
