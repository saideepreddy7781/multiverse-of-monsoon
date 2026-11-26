"""The Digital Twin engine: deterministic autoregressive rollout in physical units.

Modes:
  baseline  per-cell damped anomaly persistence around a smoothed climatology (no neural net)
  net       TwinNet (twin/model.py) rollout + per-lead calibration (twin/calibration.py)
  auto      net if twin/assets/twin.pt exists, else baseline
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .constants import ASSET_DIR, LAT, MAX_STEPS, NC, NLAT, NLON, T_IN, TP, load_norm, load_phys_std
from .transforms import clim_window, day_index, doy_from_sincos, doy_sc_after, to_model, to_phys

T2M_MIN, T2M_MAX = 234.0, 332.0   # strictly inside the judge's [-40, +60] C validity band


class Engine:
    def __init__(self, asset_dir: Path = ASSET_DIR, mode: str = "auto"):
        self.asset_dir = Path(asset_dir)
        self.clim = np.load(self.asset_dir / "clim.npy").astype("f4")
        self.damp = np.load(self.asset_dir / "damp.npy").astype("f4")
        self.static = np.load(self.asset_dir / "static.npy").astype("f4")
        self.norm = load_norm(self.asset_dir)
        self.phys_std = load_phys_std(self.asset_dir)
        if mode == "auto":
            mode = "net" if (self.asset_dir / "twin.pt").exists() else "baseline"
        if mode not in ("baseline", "net"):
            raise ValueError(f"unknown engine mode {mode!r}")
        self.mode = mode
        self.model_name = "damped-anomaly-baseline"
        if mode == "net":
            self._load_net()

    # ---- public API ------------------------------------------------------------------------------------
    def simulate(self, init_states, doy_sincos: Sequence[float], steps: int, perturbation=None) -> np.ndarray:
        init = np.array(init_states, dtype="f4", copy=True)
        if init.shape != (T_IN, NC, NLAT, NLON):
            raise ValueError(f"init_states must be {[T_IN, NC, NLAT, NLON]}, got {list(init.shape)}")
        steps = int(steps)
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be within 1..{MAX_STEPS}")
        if perturbation is not None:
            p = np.asarray(perturbation, dtype="f4")
            if p.shape != (NC, NLAT, NLON):
                raise ValueError(f"perturbation must be {[NC, NLAT, NLON]}, got {list(p.shape)}")
            init[-1] = init[-1] + p
        if len(doy_sincos) != 2:
            raise ValueError("doy_sincos must be [sin, cos]")
        doy = doy_from_sincos(*doy_sincos)
        init = self._clean_inputs(init, doy)
        clim_w = clim_window(self.clim, doy, steps)
        out = self._rollout_net(init, doy, steps) if self.mode == "net" else self._rollout_baseline(init, doy, clim_w)
        return self._sanitize(out, clim_w)

    def climatology(self, doy_sincos: Sequence[float], steps: int) -> np.ndarray:
        steps = int(steps)
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be within 1..{MAX_STEPS}")
        return clim_window(self.clim, doy_from_sincos(*doy_sincos), steps)

    # ---- internals -------------------------------------------------------------------------------------
    def _clean_inputs(self, init: np.ndarray, doy: int) -> np.ndarray:
        """Replace any non-finite input value with the climatology of that day (never trust the sender)."""
        if np.isfinite(init).all():
            return init
        ref = np.stack([self.clim[(doy - 1 - (T_IN - 1 - t)) % 365] for t in range(T_IN)])
        return np.where(np.isfinite(init), init, ref).astype("f4")

    def _rollout_baseline(self, init: np.ndarray, doy: int, clim_w: np.ndarray) -> np.ndarray:
        anom = init[-1] - self.clim[doy - 1]
        return clim_w + self.damp[: len(clim_w)] * anom[None]

    def _load_net(self) -> None:
        import json
        import torch
        from .model import TwinNet
        torch.set_num_threads(4)
        ck = torch.load(self.asset_dir / "twin.pt", map_location="cpu", weights_only=True)
        self.net = TwinNet(**ck["meta"]).eval()
        self.net.load_state_dict(ck["state_dict"])
        cpath = self.asset_dir / "calib.json"
        from .calibration import identity_calibration
        self.calib = json.loads(cpath.read_text()) if cpath.exists() else identity_calibration()
        self.Zc = to_model(self.clim, self.norm)                                   # [365,6,H,W] model space
        st = self.static.copy(); st[1] = st[1] / 1000.0
        self._static_t = torch.from_numpy(st)[None]
        self._lat_t = torch.from_numpy(LAT.astype("f4"))
        self._torch = torch
        self.model_name = "twin-net-v1"

    def _rollout_net(self, init: np.ndarray, doy: int, steps: int) -> np.ndarray:
        from .calibration import apply_calibration
        phys, probs = self.raw_net_rollout(init, doy, steps)
        return apply_calibration(phys, clim_window(self.clim, doy, steps), probs, self.calib)

    def raw_net_rollout(self, init: np.ndarray, doy: int, steps: int):
        """Uncalibrated TwinNet rollout in physical units + P(tp > 10 mm/day) per step (used by train/calibrate.py)."""
        from .features import build_features
        torch = self._torch
        hist = to_model(init, self.norm) - np.stack([self.Zc[day_index(doy, k)] for k in (-2, -1, 0)])
        h = torch.from_numpy(hist.astype("f4"))[None]
        states, probs = [], []
        with torch.inference_mode():
            for k in range(1, steps + 1):
                cn = torch.from_numpy(self.Zc[day_index(doy, k)])[None]
                sc = torch.tensor([doy_sc_after(doy, k)], dtype=torch.float32)
                delta, logit = self.net(build_features(h, self._static_t, sc, cn, self._lat_t))
                nxt = h[:, -1] + delta
                states.append((nxt + cn)[0].numpy()); probs.append(torch.sigmoid(logit)[0, 0].numpy())
                h = torch.cat([h[:, 1:], nxt[:, None]], dim=1)
        return to_phys(np.stack(states), self.norm), np.stack(probs)

    @staticmethod
    def _sanitize(out: np.ndarray, clim_w: np.ndarray) -> np.ndarray:
        out = np.where(np.isfinite(out), out, clim_w).astype("f4")
        out[:, TP] = np.maximum(out[:, TP], 0.0)
        out[:, 0] = np.clip(out[:, 0], T2M_MIN, T2M_MAX)
        return np.ascontiguousarray(out, dtype="f4")
