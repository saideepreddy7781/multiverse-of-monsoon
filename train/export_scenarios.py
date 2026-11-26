"""Export a few named historical start states for the dashboard's scenario picker.

    python -m train.export_scenarios

These are DEMO INPUTS for the dashboard only (3 input days + the observed 10 days, for an honest
"twin vs reality" view). The server never reads them; every forecast shown is a live call to the twin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.data import load_dataset

# name -> (year, day-of-year of the LAST input day, label)
SCENARIOS = {
    "monsoon_onset": (2021, 155, "Monsoon onset over Kerala, early June 2021"),
    "active_monsoon": (2021, 196, "Active monsoon spell, mid-July 2021"),
    "kerala_floods": (2018, 226, "Kerala extreme rainfall, mid-August 2018"),
    "heatwave": (2019, 152, "North India heatwave, early June 2019"),
    "cyclone_amphan": (2020, 139, "Super cyclone Amphan, Bay of Bengal, May 2020"),
    "cyclone_tauktae": (2021, 133, "Cyclone Tauktae, Arabian Sea, May 2021"),
    "winter_wd": (2021, 20, "Western disturbance, January 2021"),
}
DECIMALS = [2, 2, 2, 2, 0, 2]


def _round(a: np.ndarray) -> list:
    out = a.astype("f8").copy()
    for c, d in enumerate(DECIMALS):
        out[..., c, :, :] = np.round(out[..., c, :, :], d)
    return out.tolist()


def export(nc: Path, out: Path, steps: int = 10) -> list[dict]:
    ds = load_dataset(nc); out.mkdir(parents=True, exist_ok=True); index = []
    for key, (year, doy, label) in SCENARIOS.items():
        i = int(np.where((ds.year == year) & (ds.doy == doy))[0][0])
        ang = 2 * np.pi * doy / 365.0
        rec = {"key": key, "label": label, "year": year, "doy": doy,
               "doy_sincos": [float(np.sin(ang)), float(np.cos(ang))],
               "init_states": _round(ds.X[i - 2:i + 1]), "observed": _round(ds.X[i + 1:i + 1 + steps])}
        (out / f"{key}.json").write_text(json.dumps(rec, separators=(",", ":")))
        index.append({"key": key, "label": label, "year": year, "doy": doy})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", type=Path, default=Path("data/india_climate_train.nc"))
    ap.add_argument("--out", type=Path, default=Path("dashboard/public/scenarios"))
    a = ap.parse_args()
    print(json.dumps(export(a.nc, a.out), indent=1))
