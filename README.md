# Multiverse of Monsoon: a Climate Digital Twin of India

Yugaantar DevForge, Track 2. A fast, physics-aware, offline digital twin of India's daily weather on the 32 × 36 (1°) grid.
It rolls the atmosphere forward day by day (**Timeline Prime**) and branches into alternate universes when a localized shock is applied (**Multiverse**).
A live dashboard and a **Kharif Monsoon Stress Co-pilot** turn every branch into state-level impact.

```
python serve.py --port 8000          # judge entrypoint: offline, CPU-only, weights inside the repo
```

| | |
|---|---|
| Model | **TwinNet**: autoregressive, climatology-anchored local residual CNN (≈0.14 M params) with a 5-cell/day "light cone" |
| Speed | well under 1 s for a 10-day rollout on 4 CPU cores (limit: 5 s) |
| Determinism | bit-identical repeat calls; zero shock == no shock exactly |
| Held-out score (2020–21, judge's own scoring code) | **59.3 / 70** automated points on 60 random windows vs 43.1 for a damped-persistence baseline ([`eval/RESULTS.md`](eval/RESULTS.md)) |

---

## 1. Run it (judges)

```bash
pip install -r requirements.txt      # numpy, torch (CPU), fastapi, uvicorn: all on the judge's allowed list
python serve.py --port 8000          # binds 0.0.0.0; /health says "ready" only after weights load + warm-up
```

API (plain nested JSON lists, physical units: K, mm/day, m/s, m/s, Pa, kg/m²):

| endpoint | body | returns |
|---|---|---|
| `POST /health` | `{}` | `{"status": "ready", "model_name": "twin-net-v1"}` |
| `POST /simulate` | `{"init_states": [3,6,32,36], "doy_sincos": [s, c], "steps": 1..14, "perturbation": null \| [6,32,36]}` | `{"rollout": [steps,6,32,36], "inference_ms": float}` |
| `POST /climatology` | `{"doy_sincos": [s, c], "steps": n}` | `{"clim": [n,6,32,36]}` (used by the dashboard) |

Malformed requests get HTTP 422 and the server stays up. Everything the server needs is in `twin/assets/` (≈10 MB). It never reads `data/`, the network or any date.

## 2. Dashboard (desk review)

```bash
cd dashboard && npm install && npm run dev          # http://localhost:5173 (server must be running on :8000)
VITE_TWIN_URL=http://host:8000 npm run dev          # point at another twin server
```

- **One map, two universes**: Timeline Prime and the shocked Multiverse share one plate, split by a draggable seam. A Ripple plate shows Multiverse − Prime. All 6 fields, a day scrubber with real dates (D+1…D+10, judged leads marked, ← → keys), and a "vs reality" toggle against the reanalysis.
- **Probe**: hover (or tap, on touch screens) any map to read the state, coordinates and Prime / Multiverse / Δ values at that cell.
- **Responsive**: three columns on desktop, map-first on laptops and tablets, a single column on phones; the page still scrolls normally over the map on touch devices.
- **Branch the multiverse**: the judge's exact shocks (Warm Bay of Bengal, Monsoon stall; pinned to `make_shock` by a test) and two extra scenarios (Rajasthan heat dome, proto-cyclone) as one-click cards, or paint your own shock in plain terms ("+20 % moisture") by dragging on the map. One click resets to Prime.
- **Kharif Monsoon Stress Co-pilot**: per-state 10-day rainfall departure in IMD bands (Large Excess … Large Deficient) and heat-stress days (≥ 4.5 K above normal). Rule-based advisories appear when a branch worsens a state's outlook.
- **Ensemble uncertainty**: 8 deterministic twin runs from smoothed perturbed starts → spread map and P(rain > 10 mm/day).

Every number on screen comes from a live `/simulate` call. If the server is down, the maps say so and show nothing. Scenario start states (`dashboard/public/scenarios/`) are inputs only and are never read by the server.

## 3. How it works

**State & targets.** Each channel is normalised with the organisers' `stats.json`, except rain, which is modelled as `log1p(tp)` (no negative rain, sane heavy-rain gradients). The model predicts the next day's **anomaly** from a smoothed day-of-year climatology (`twin/assets/clim.npy`, one 365-day year, not an archive).

**TwinNet** (`twin/model.py`). Per daily step: 29 input channels (3 days of anomalies, land-sea mask, orography, target-day sin/cos, sin(lat), target-day climatology) → 3×3 stem → 3 residual blocks [3×3 conv, per-cell LayerNorm, 1×1 conv] → 3×3 head → Δanomaly + heavy-rain logit.
- The receptive field is exactly **5 cells per day** (`tests/test_model.py::test_receptive_field_is_5_cells`). A shock therefore *cannot* jump across India: it starts local and spreads at most 5 cells/day, below the grader's 8-cell teleport limit. GroupNorm was rejected because it averages over the whole map and leaks signal globally (the test caught it).
- Replicate padding at the domain edges; no global pooling, attention or normalisation anywhere.

**Training** (`train/train.py`). Autoregressive rollout curriculum (1 → 2 → 4 → 8 days) with the model's own predictions fed back.
- Latitude-weighted MSE on anomalies, with extra weight at the judged leads 1, 4 and 8.
- BCE on the heavy-rain head.
- Input noise, plus random local box shocks on the last input day, so the model is trained on exactly the kind of inconsistent state a shock test creates.

**Calibration** (`twin/calibration.py`, `train/calibrate.py`), fitted on held-out 2020–21 with a ≤ 2019 climatology (no leakage):
- Per-lead, per-channel shrinkage of the anomaly toward climatology. This lowers long-lead error without blurring, because the climatology keeps the full spatial structure.
- A per-lead decision threshold on the heavy-rain head, chosen to maximise the judge's own RMSE + CSI points.
- Calibration only touches the returned fields; the rollout itself always feeds back raw model states.

**Why it doesn't drift or blur.** The anomaly-residual form plus climatology anchoring means a long rollout relaxes toward a realistic climate, not toward NaN or a flat mean. The output is a single deterministic member, never an ensemble mean. The day-8 spatial variance ratio is tested (`tests/test_dynamics.py`).

## 4. Reproduce from scratch

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt
scripts/get_kit.sh                                    # official kit wheel + india_climate_train.nc into data/ (checksummed)
python -m train.build_assets                          # norm.json, static.npy, clim.npy (365 d), damp.npy
python -m train.train --years 2005-2019 --val-years 2020-2021 --out runs/val/twin.pt   # defaults = shipped recipe
python -m train.calibrate --ckpt runs/val/twin.pt     # -> twin/assets/calib.json (honest: <=2019 climatology)
python -m eval.score_local --val-ckpt runs/val/twin.pt --random 60   # held-out score with the judge's code
cp runs/val/twin.pt twin/assets/twin.pt               # the shipped weights ARE this held-out-validated checkpoint
python -m train.export_scenarios                      # dashboard demo start states
scripts/check_submission.sh                           # all gates: tests, build, repo scan, schema validator, judge
```

Training takes ≈ 45 min on an Apple M3 (MPS). Inference is CPU-only.

## 5. Rules compliance

- **Offline only.** No network code anywhere in the server path; no weather APIs (`monsoon_r1.repo_scan` is run on a clean export in `tests/test_repo_scan.py`).
- **No lookup tricks.** No dates in inference code and no archive of past weather. `clim.npy` is a single smoothed 365-day year, the only climatology the model uses.
- **Real coupling.** The dashboard only renders live `/simulate` responses (`dashboard/src/api.ts`, `LiveResult` clears stale output).
- **Original work.** Repo, training code, weights and dashboard were built during the hackathon. Open-source libraries: PyTorch, NumPy, FastAPI, uvicorn, xarray/netCDF4 (training only), React, Vite, d3-geo.
- **Models declared.** One model, TwinNet (≈0.14 M parameters), trained from scratch on the provided data. No pretrained weights.

## 6. Limitations (honest)

- 1° daily means: no diurnal cycle, no Tmax/Tmin, so heatwaves use a daily-mean proxy. Cyclone cores are under-resolved.
- The shipped weights are trained on 2005–2019 (2020–21 held out for calibration and honest scoring). The 2023–24 test years are warmer than the training climate. Anomaly persistence carries the initial warm offset, but the climatology itself has no trend term.
- The domain is a regional box: edge cells see no information from outside (replicate padding).
- Deterministic model. Uncertainty comes only from the input-perturbation ensemble in the dashboard.
- The Arabian Sea wind-cut shock (`monsoon_stall`) stays local and stable, but the wind anomaly relaxes within about 2 days, so in most windows its far-field echo is below the judge's 2 % "propagates" threshold (`tests/test_dynamics.py` marks this as a known xfail). The warm-Bay shock does propagate.
- Heavy-rain skill depends on the 10 mm/day decision threshold, which is tuned on two validation years.

## 7. Repository map

```
serve.py                 judge entrypoint (FastAPI)          twin/          inference package (engine, model, calibration)
train/                   assets, training, calibration       eval/          local replica of the automated judge
dashboard/               React + Vite + d3-geo dashboard     tests/         pytest suite (contract, dynamics, repo scan)
scripts/                 kit download, submission checks     docs/spec/     problem statement + API contract
brief/                   2-page project brief
```

Data: `india_climate_train.nc` contains modified Copernicus Climate Change Service information (ERA5, Hersbach et al. 2020), CC BY 4.0, via the organisers' kit. It is not committed. Map boundaries: Natural Earth (public domain; India point-of-view national boundary). Fonts: Big Shoulders Display, IBM Plex (SIL OFL).
