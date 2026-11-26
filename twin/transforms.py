"""Physical <-> model-space transforms and calendar helpers. Works on any array whose last 3 axes are (6, 32, 36)."""
from __future__ import annotations

import math

import numpy as np

from .constants import TP, Norm

_SHAPE = (-1, 1, 1)


def to_model(x: np.ndarray, norm: Norm) -> np.ndarray:
    z = np.array(x, dtype="f4", copy=True)
    z[..., TP, :, :] = np.log1p(np.maximum(z[..., TP, :, :], 0.0))
    return ((z - norm.mean.reshape(_SHAPE)) / norm.std.reshape(_SHAPE)).astype("f4")


def to_phys(z: np.ndarray, norm: Norm) -> np.ndarray:
    x = (np.asarray(z, "f4") * norm.std.reshape(_SHAPE) + norm.mean.reshape(_SHAPE)).astype("f4")
    x[..., TP, :, :] = np.maximum(np.expm1(np.clip(x[..., TP, :, :], -20.0, 8.0)), 0.0)
    return x


def doy_from_sincos(s: float, c: float) -> int:
    """Inverse of [sin(2 pi doy/365), cos(2 pi doy/365)] -> day of year in 1..365 (366 lands on 1)."""
    ang = math.atan2(float(s), float(c)) % (2 * math.pi)
    d = int(round(ang * 365.0 / (2 * math.pi))) % 365
    return 365 if d == 0 else d


def clim_window(clim: np.ndarray, doy: int, steps: int) -> np.ndarray:
    """Climatology for the `steps` days after `doy` (1-based), wrapping across the year end."""
    idx = [(doy + k - 1) % 365 for k in range(1, steps + 1)]
    return np.asarray(clim[idx], "f4")


def day_index(doy: int, k: int) -> int:
    """0-based climatology row for the day k days after `doy` (k=0: that day, k<0: earlier input days).
    The ONE calendar convention used by both training and inference."""
    return (int(doy) - 1 + int(k)) % 365


def doy_sc_after(doy: int, k: int) -> tuple[float, float]:
    """[sin, cos] of the day k days after `doy`, in the judge's 365-day convention."""
    d = int(doy) + int(k)
    return (math.sin(2 * math.pi * d / 365.0), math.cos(2 * math.pi * d / 365.0))
