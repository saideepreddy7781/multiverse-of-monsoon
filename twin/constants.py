"""Grid, channel and asset conventions shared by the server, the engine and the training code."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
NC, NLAT, NLON = 6, 32, 36
T_IN = 3
MAX_STEPS = 14
TP = 1  # index of the precipitation channel
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)
ASSET_DIR = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class Norm:
    """Per-channel mean/std in MODEL space (channel 1 describes log1p(tp), not tp)."""
    mean: np.ndarray
    std: np.ndarray


def load_norm(asset_dir: Path = ASSET_DIR) -> Norm:
    d = json.loads((Path(asset_dir) / "norm.json").read_text())
    return Norm(mean=np.asarray(d["mean"], "f4"), std=np.asarray(d["std"], "f4"))


def load_phys_std(asset_dir: Path = ASSET_DIR) -> np.ndarray:
    """Physical per-channel std from the organisers' stats.json (the scale the judge uses)."""
    return np.asarray(json.loads((Path(asset_dir) / "stats.json").read_text())["std"], "f4")
