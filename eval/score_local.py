"""Local replica of the Round 1 automated judge (70 of the 100 points), built ONLY from the kit's scoring functions.

    python -m eval.score_local --nc data/india_climate_train.nc [--random 60] [--mode net|baseline]

Hidden judge windows are from 2023-24; we stand in with held-out 2020-21 windows. The climatology REFERENCE is
built from years <= 2019 only, so nothing about the validation years leaks into the reference.
Calls engine.simulate directly (no HTTP).
"""
from __future__ import annotations

import argparse
import numpy as np
from monsoon_r1 import scoring as S
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, doy_sincos

from twin.constants import load_phys_std
from twin.transforms import clim_window

LEADS = (1, 4, 8)
STEPS = 10
SHOCK_BOXES = {"warm_ocean": BOX_BAY_OF_BENGAL, "monsoon_stall": BOX_ARABIAN_SEA}
# (year, day-of-year of the LAST input day) for the five regimes the judge names
NAMED = {"monsoon_onset": (2021, 155), "heavy_rain": (2021, 196), "heatwave": (2020, 146),
         "cyclone_amphan": (2020, 139), "winter_wd": (2021, 20)}


def _index(ds, year, doy):
    return int(np.where((ds.year == year) & (ds.doy == doy))[0][0])


def named_windows(ds) -> dict:
    idx = {k: _index(ds, *v) for k, v in NAMED.items()}
    return {"names": list(idx), "windows": list(idx.values()), "shock": idx["heavy_rain"]}


def random_windows(ds, n: int, years=(2020, 2021), seed: int = 0) -> list[int]:
    ok = np.isin(ds.year, years)
    cand = [i for i in range(2, len(ds.X) - STEPS) if ok[i - 2] and ok[i + STEPS]]
    return sorted(np.random.default_rng(seed).choice(cand, size=min(n, len(cand)), replace=False).tolist())


_CLIM_CACHE: dict[int, np.ndarray] = {}


def _reference_clim(ds) -> np.ndarray:
    if id(ds) not in _CLIM_CACHE:
        from train.build_assets import climatology
        _CLIM_CACHE[id(ds)] = climatology(ds, ds.year <= 2019)
    return _CLIM_CACHE[id(ds)]


def score_engine(engine, ds, windows: list[int], shock_window: int) -> dict:
    std = load_phys_std()
    clim_ref = _reference_clim(ds)
    L = [k - 1 for k in LEADS]
    ss_w, csi_w, ratios, valid, lead4, per = [], [], [], [], [], []
    for i in windows:
        init, sc = ds.X[i - 2:i + 1], doy_sincos(int(ds.doy[i]))
        pred = np.asarray(engine.simulate(init, sc, STEPS, None), "f4")
        truth = ds.X[i + 1:i + 1 + STEPS]
        bad = S.validity(pred, STEPS); valid.append(not bad)
        if bad:
            ss_w.append(0.0); csi_w.append(0.0); per.append({"i": i, "invalid": bad}); continue
        pers = np.repeat(ds.X[i][None], len(L), axis=0)
        clim = clim_window(clim_ref, int(ds.doy[i]), STEPS)[L]
        sk = S.skill_vs_best_ref(pred[L], truth[L], pers, clim)
        ss_w.append(float(np.nanmean(sk["ss"])))
        cs = S.csi_skill(S.csi(pred[L, 1], truth[L, 1]), S.csi(pers[:, 1], truth[L, 1]), S.csi(clim[:, 1], truth[L, 1]))
        csi_w.append(cs)
        ratios.append(S.variance_ratio(pred[7], truth[7]))
        r4 = S.rmse_lat(pred[3:4], truth[3:4]); p4 = S.rmse_lat(ds.X[i][None], truth[3:4])
        lead4.append(float(np.mean(1 - r4 / p4)))
        per.append({"i": i, "ss": ss_w[-1], "csi_skill": cs, "ss_lead4_vs_persist": lead4[-1]})
    fp = S.forecast_points(ss_w, csi_w)
    blur = S.anti_blur_points(np.array(ratios)) if ratios else 0.0

    init, sc = ds.X[shock_window - 2:shock_window + 1], doy_sincos(int(ds.doy[shock_window]))
    base = np.asarray(engine.simulate(init, sc, STEPS, None), "f4")
    shocks = {}
    for name, box in SHOCK_BOXES.items():
        out = np.asarray(engine.simulate(init, sc, STEPS, S.make_shock(name, init[-1], std)), "f4")
        valid.append(not S.validity(out, STEPS))
        shocks[name] = S.causality_checks(base, out, box, std)
    null_ok = S.null_consistent(base, np.asarray(engine.simulate(init, sc, STEPS, S.make_shock("null", init[-1], std)), "f4"), std)
    caus = S.causality_points(list(shocks.values()), null_ok)
    gate = bool(all(valid) and lead4 and np.mean(lead4) > 0 and any(r["nonzero"] and r["localized"] for r in shocks.values()))
    return {"rmse_pts": fp["rmse_pts"], "csi_pts": fp["csi_pts"], "mean_ss": fp["mean_ss"], "mean_csi_skill": fp["mean_csi_skill"],
            "blur_pts": blur, "blur_ratios": np.nanmean(ratios, axis=0).tolist() if ratios else [],
            "causality_pts": caus, "null_ok": null_ok, "shocks": shocks,
            "auto_total": fp["rmse_pts"] + fp["csi_pts"] + blur + caus, "gate_passed": gate, "per_window": per}


def report(r: dict, title: str) -> str:
    lines = [f"## {title}", "", "| component | points |", "|---|---|",
             f"| RMSE skill (mean SS {r['mean_ss']:.3f}) | {r['rmse_pts']:.1f} / 30 |",
             f"| heavy-rain CSI (mean skill {r['mean_csi_skill']:.3f}) | {r['csi_pts']:.1f} / 15 |",
             f"| anti-blur (day-8 var ratios {np.round(r['blur_ratios'], 2).tolist()}) | {r['blur_pts']:.1f} / 10 |",
             f"| causality (null ok: {r['null_ok']}) | {r['causality_pts']:.1f} / 15 |",
             f"| **automated total** | **{r['auto_total']:.1f} / 70** |", "", f"gate passed: {r['gate_passed']}", ""]
    for n, c in r["shocks"].items():
        lines.append(f"- {n}: nonzero={c['nonzero']} localized={c['localized']} (day-1 near {c['near_frac_day1']:.2f}) "
                     f"propagates={c['propagates']} stable={c['stable']} far_frac_max={c['far_frac_max']:.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default="data/india_climate_train.nc")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--val-ckpt", default=None, help="honest held-out run: this checkpoint + <=2019 climatology + calib.json")
    a = ap.parse_args()
    from train.data import load_dataset
    from twin.engine import Engine
    ds = load_dataset(a.nc); w = named_windows(ds)
    if a.val_ckpt:
        import json, tempfile
        from pathlib import Path
        from twin.constants import ASSET_DIR
        from train.calibrate import validation_assets
        calib = json.loads((ASSET_DIR / "calib.json").read_text()) if (ASSET_DIR / "calib.json").exists() else None
        eng = Engine(asset_dir=validation_assets(ds, Path(a.val_ckpt), Path(tempfile.mkdtemp()), calib), mode="net")
    else:
        eng = Engine(mode=a.mode)
    print(report(score_engine(eng, ds, w["windows"], w["shock"]), f"{eng.model_name}: 5 named windows"))
    if a.random:
        print(report(score_engine(eng, ds, random_windows(ds, a.random), w["shock"]), f"{eng.model_name}: {a.random} random windows"))
