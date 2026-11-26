"""Per-lead post-hoc calibration, fitted on validation years by train/calibrate.py.

1. Climatology blend: out = clim + beta[k, c] * (roll - clim). Shrinks the unpredictable part of the anomaly at long
   leads (lower RMSE) while keeping the spatial structure of the climatology (no blur).
2. Heavy-rain decision: where the rain head's P(tp > 10 mm/day) exceeds tau[k], rain is raised to at least heavy_floor.
Calibration only touches the RETURNED fields; the autoregressive loop always feeds back raw model states.
"""
from __future__ import annotations

import numpy as np

from .constants import MAX_STEPS, NC, TP


def identity_calibration() -> dict:
    return {"beta": [[1.0] * NC] * MAX_STEPS, "tau": [2.0] * MAX_STEPS, "heavy_floor": 10.5}


def apply_calibration(roll: np.ndarray, clim: np.ndarray, rain_prob: np.ndarray, calib: dict) -> np.ndarray:
    S = len(roll)
    beta = np.asarray(calib["beta"], "f4")[:S, :, None, None]
    tau = np.asarray(calib["tau"], "f4")[:S, None, None]
    out = (beta * roll + (1.0 - beta) * clim).astype("f4")   # exact at beta = 0 and beta = 1
    heavy = np.asarray(rain_prob) > tau
    out[:, TP] = np.where(heavy, np.maximum(out[:, TP], np.float32(calib["heavy_floor"])), out[:, TP])
    return out
