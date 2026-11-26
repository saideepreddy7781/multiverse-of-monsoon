# Multiverse of Monsoon — Climate Digital Twin Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CPU-only Climate Digital Twin of India (32×36 grid, 6 channels) behind `python serve.py --port 8000` that maxes the automated Round 1 score (70 auto points + 15 repo + 15 brief), plus a live shock-painting dashboard and a Kharif-monsoon impact module for the desk review.

**Architecture:** An autoregressive, climatology-anchored **local residual CNN** ("TwinNet") predicts the next day's *anomaly* from the last 3 days. Its receptive field is capped at ±5 cells per step, which gives it a physical "light cone" (≤5 cells/day, below the grader's 8 cells/day teleport limit). That cap is what makes shocks stay local and then spread. Post-hoc per-lead calibration blends toward climatology, which cuts long-lead RMSE without blurring. A heavy-rain probability head sets the 10 mm/day decision for the CSI score. The dashboard (Vite + React + TS + d3-geo) is a separate app that only talks to `/simulate` and `/climatology` over HTTP.

**Tech Stack:** Python 3.10+, PyTorch (CPU at inference, MPS for training on the M3), numpy, xarray + netCDF4 (training only), FastAPI + uvicorn, pytest. Kit `monsoon_r1` v1.0.0 for scoring and validation. Dashboard: Vite, React 18, TypeScript, d3-geo, vitest.

**Spec:** `docs/spec/track2_problem_statement.md` (PS) and `docs/spec/R1_CONTRACT.md` (exact API + scoring). The grader's scoring code is public in the kit (`monsoon_r1/scoring.py`, `monsoon_r1/repo_scan.py`), so we score ourselves with the *same functions*.

## Why Track 2, and what "perfect" means here

- It is the only track whose grader is published as code. We can reproduce the automated 70 points and the 15-point repo scan locally and optimise against them directly. The DOOM template is still an empty README, and the Secret Wards attacker is hidden.
- It runs CPU-only on a tiny grid, so it trains on this M3 in minutes.
- Baselines measured on held-out 2020–21 (`docs/spec/baseline_check.py`, 60 windows):
  - Mean SS vs best ref: persistence −0.186, climatology −0.051, per-cell damped anomaly persistence **+0.078**. Full 30 pts needs **0.12**, so a learned model clears it.
  - Heavy-rain CSI@10 mm: persistence 0.205, climatology 0.136, damped 0.205 (skill −0.01). Full 15 pts needs CSI skill 0.10, i.e. **CSI ≈ 0.285**. **This is the hardest automated item.** Hence the dedicated rain head + threshold calibration.
  - Day-8 variance ratio of the damped baseline: 0.64–1.0 for every channel. Anti-blur is safe as long as we never output an ensemble mean.
  - RMSE/std: persistence wins at lead 1, climatology wins from lead 4. The model has to relax smoothly to climatology.
- Score targets (local judge, Task 3): forecast ≥ 40/45, anti-blur 10/10, causality 15/15, repo 15/15. Stage 2 is won on the dashboard, the live shock and the impact story (Tasks 9–11).

## Global Constraints

- Server: `python serve.py --port 8000` at repo root, binds `0.0.0.0`, `POST /health` → `{"status":"ready","model_name":...}`, `POST /simulate` body `{"init_states":[3,6,32,36],"doy_sincos":[s,c],"steps":int,"perturbation":null|[6,32,36]}` → `{"rollout":[steps,6,32,36],"inference_ms":float}`. Nested JSON lists, physical units.
- Channels in order: t2m (K), tp (mm/day), u10 (m/s), v10 (m/s), msl (Pa), tcwv (kg/m²). Grid lat 6.5..37.5 S→N, lon 65.5..100.5 W→E.
- `doy_sincos` = `[sin(2π·doy/365), cos(2π·doy/365)]` of the LAST input day. `rollout[k]` is day k+1. `perturbation` is added to `init_states[-1]` before simulating.
- Steps 1..14 (`MAX_STEPS = 14`), 10 steps in < 5.0 s on 4 CPU cores, 6 GB RAM, no GPU, no internet, repo read-only (write only under `/tmp`).
- Validity on every output: all finite, tp ≥ 0, t2m within [233.15, 333.15] K.
- Null shock: output must equal the unperturbed call within 1e-3 × channel std, so the engine must be **deterministic**.
- Inference-time libraries only: torch (CPU), numpy, scipy, pandas, xarray, scikit-learn, lightgbm, onnxruntime, fastapi, flask, uvicorn, gunicorn. `serve.py` and everything it imports must not import xarray/netCDF4 (keep the server lean).
- Repo-scan rules (`monsoon_r1/repo_scan.py`):
  - No `.nc`/`.grib`/`.zarr` files committed (−2 each). `data/` is gitignored.
  - No `.npy`/`.npz` with first dim > 400 and last dims (32, 36). Climatology is stored as **365** days.
  - Inference code (`serve.py` + transitive local imports) has no date literals (`YYYY-MM-DD`, `YYYYMMDD`), no `date(20…`, no weather-API names, no streamlit/gradio/plotly/matplotlib.
  - **Only `serve.py` may contain the string `/simulate` or a quoted `"simulate"`/`'simulate'`** in any `.py` file. Any other `.py` file containing it becomes an "inference file". The dashboard is TypeScript, so it is unaffected.
  - The training file contains `.backward(` and is not imported by `serve.py`. Weights file `twin/assets/twin.pt` is > 1 KB and committed as a **normal git object, not LFS**, because an un-pulled LFS pointer would crash the offline run.
- Weights + assets total well under 2 GB (target < 30 MB).
- Repo is public, created during the hackathon. README explains train + run. Dashboard code lives in `dashboard/`, separate from the server.

## Review Focus

1. **Extreme initial states** (cyclone: tp ≈ 300 mm/day, msl ≈ 97,000 Pa): the rollout must stay valid for 14 steps. Test `test_extreme_init_stays_valid` in Task 7.
2. **Weak-wind season shock** (monsoon_stall on a January window, where −40 % of near-zero wind is tiny): the response must still be ≥ 1e-3 std somewhere and localised. Test `test_stall_shock_january_nonzero` in Task 7.
3. **Year-boundary rollouts** (last input day doy 360–365, and sincos for doy 365 ≈ doy 0): climatology lookup must wrap to day 1. Test `test_clim_wraps_year_end` in Task 1.
4. **Bad requests** (`steps` 0 or 15, wrong shapes, non-numeric values): must return HTTP 422 and keep the server alive. Test `test_bad_requests_return_422` in Task 8.
5. **Dashboard with the server down or slow**: the UI must show an error and never display stale or pre-rendered output as live (PS "real coupling" rule). Test `simulateClient rejects on non-200 and clears result` in Task 9.

---

## File Structure

```
serve.py                      FastAPI server (only file mentioning /simulate)
twin/__init__.py
twin/constants.py             grid, channels, MAX_STEPS, ASSET_DIR, Norm + load_norm
twin/transforms.py            phys<->model space (log1p for tp), doy_from_sincos, clim_window
twin/features.py              build_features(): the single feature builder shared by train + engine
twin/model.py                 TwinNet (local residual CNN, RF ±5 cells)
twin/calibration.py           apply_calibration(): climatology blend + heavy-rain floor
twin/engine.py                Engine: loads assets, deterministic autoregressive rollout
twin/assets/                  stats.json norm.json static.npy clim.npy damp.npy twin.pt calib.json
train/data.py                 load_dataset, year splits, RolloutDataset
train/build_assets.py         writes norm.json static.npy clim.npy damp.npy
train/train.py                curriculum rollout training (has .backward)
train/calibrate.py            fits calib.json on validation years
train/export_scenarios.py     writes dashboard/public/scenarios/*.json
eval/score_local.py           local replica of the automated judge (kit scoring functions)
scripts/get_kit.sh            downloads kit wheel + data into data/, pip installs kit
tests/                        pytest suites per task
dashboard/                    Vite + React + TS app (map, shock painter, impact)
brief/brief.md                2-page brief source -> brief/brief.pdf
```

---

### Task 1: Scaffold, kit install, assets builder, transforms

**Files:**
- Create: `.gitignore` (`data/`, `runs/`, `.venv/`, `node_modules/`, `__pycache__/`, `dashboard/dist/`), `requirements.txt` (`numpy torch fastapi uvicorn`), `requirements-train.txt` (`xarray netCDF4 pytest httpx`), `scripts/get_kit.sh`, `twin/__init__.py`, `twin/constants.py`, `twin/transforms.py`, `train/__init__.py`, `train/data.py` (only `load_dataset` in this task), `train/build_assets.py`
- Test: `tests/test_transforms.py`, `tests/test_assets.py`

**Interfaces:**
- Produces:
  - `twin.constants`: `CHANNELS`, `NC=6`, `NLAT=32`, `NLON=36`, `T_IN=3`, `MAX_STEPS=14`, `LAT: np.ndarray[32]`, `ASSET_DIR: Path` (= `twin/assets`), `@dataclass Norm(mean: np.ndarray[6], std: np.ndarray[6])`, `load_norm(asset_dir=ASSET_DIR) -> Norm`. `Norm` describes *model space*: channel 1 holds the mean/std of `log1p(tp)`.
  - `twin.transforms`: `to_model(x: np.ndarray, norm) -> np.ndarray` and `to_phys(z, norm) -> np.ndarray` (operate on any array whose last 3 axes are `(6,32,36)`, tp via `log1p`/`expm1`, `to_phys` clamps tp ≥ 0); `doy_from_sincos(s: float, c: float) -> int` in 1..365; `clim_window(clim: np.ndarray[365,6,32,36], doy: int, steps: int) -> np.ndarray[steps,6,32,36]` = clim days `doy+1 … doy+steps` wrapped mod 365 (doy is 1-based, the array index is `doy-1`).
  - `train.data.load_dataset(nc_path) -> Dataset` dataclass `(X: f32[T,6,32,36], doy: int[T] (366 mapped to 365), year: int[T], static: f32[2,32,36])`.
  - Assets written by `python -m train.build_assets --nc data/india_climate_train.nc`: `stats.json` (copied), `norm.json`, `static.npy` (2,32,36; orography divided by 1000), `clim.npy` (365,6,32,36, physical units, ±7-day circular smoothing over all years 2005–2021), `damp.npy` (14,6,32,36: per-cell, per-lead anomaly regression coefficient α_k, clipped to [0,1], fitted on years ≤ 2019).

- [ ] **Step 1:** `git init`, create a `uv venv .venv --python 3.11`, run `scripts/get_kit.sh` (it does `gh release download v1.0.0 -R OfficialAbhinavSingh/yug-monsoon-kit` into `data/`, checks `SHA256SUMS.txt`, then runs `pip install data/monsoon_r1_kit-1.0.0-py3-none-any.whl`). Install both requirements files. Check: `python -c "import monsoon_r1.scoring"` exits 0.
- [ ] **Step 2: Write failing tests**

```python
# tests/test_transforms.py
def test_roundtrip_phys_model(): x = random physical state [3,6,32,36] with tp>=0; assert np.allclose(to_phys(to_model(x,n),n), x, rtol=1e-4, atol=1e-3)
def test_to_phys_rain_nonneg(): z = full(-50) in model space; assert to_phys(z,n)[...,1,:,:].min() >= 0
def test_doy_from_sincos_all_days(): for d in 1..365: assert doy_from_sincos(*monsoon_r1.contract.doy_sincos(d)) == d
def test_clim_wraps_year_end(): clim[i] = i (filled); w = clim_window(clim, 364, 3); assert [w[k,0,0,0] for k in 0..2] == [364, 0, 1]   # doy 365, 1, 2
```
```python
# tests/test_assets.py  (skip if twin/assets/clim.npy missing)
def test_asset_shapes(): clim.npy == (365,6,32,36); static.npy == (2,32,36); damp.npy == (14,6,32,36); 0<=damp<=1
def test_clim_physical(): clim[:,0] in (233,333); clim[:,1] >= 0
def test_norm_tp_is_log_space(): load_norm().mean[1] < 3   # log1p mean, not the raw 3.6
```
- [ ] **Step 3:** Run `pytest tests/test_transforms.py tests/test_assets.py -v`. Expect FAIL (imports missing).
- [ ] **Step 4:** Implement the modules above, run `python -m train.build_assets --nc data/india_climate_train.nc`, re-run the tests. Expect PASS.
- [ ] **Step 5:** Commit `feat: scaffold, kit install, assets builder and transforms`.

---

### Task 2: Engine v0 (damped-anomaly baseline) + server — first submittable repo

**Files:**
- Create: `twin/engine.py`, `serve.py` (start from kit `template/serve.py`)
- Test: `tests/conftest.py` (session fixture `window`: a real 3-day init + 10-day truth + doy_sincos from `data/`, skip if data missing), `tests/test_engine_contract.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: Task 1 `load_norm`, `doy_from_sincos`, `clim_window`, assets.
- Produces: `class Engine(asset_dir: Path = ASSET_DIR, mode: str = "auto")` with `.model_name: str`, `.simulate(init_states: f32[3,6,32,36], doy_sincos: Sequence[float], steps: int, perturbation: f32[6,32,36] | None) -> f32[steps,6,32,36]`, `.climatology(doy_sincos, steps) -> f32[steps,6,32,36]`.
  - `mode="auto"` uses `twin.pt` if present (Task 7), otherwise the baseline. `"baseline"` means damped persistence `clim_k + damp[k-1]·(x_last − clim_doy)` with `model_name="damped-anomaly-baseline"`. `"net"` is added in Task 7.
  - The engine always applies `x = init[-1] + perturbation` first.
  - It finishes with `sanitize()`: `nan_to_num`, then replace any non-finite value with climatology, `tp ≥ 0`, clip t2m to [234, 332].
  - `serve.py` keeps the starter's routes. `app` is importable without starting uvicorn, the `Engine` is created once at import and warmed with one dummy call, and `steps` is validated to 1..14.

- [ ] **Step 1: Write failing tests** (`tests/test_engine_contract.py`, parametrised later over both engine modes)

```python
def test_shape_and_dtype(): out = eng.simulate(init, sc, 10, None); assert out.shape == (10,6,32,36) and out.dtype == np.float32
def test_validity_14_steps(): assert monsoon_r1.scoring.validity(eng.simulate(init, sc, 14, None), 14) == []
def test_null_shock_identical(): assert scoring.null_consistent(eng.simulate(init,sc,10,None), eng.simulate(init,sc,10,np.zeros((6,32,36),'f4')), std)
def test_perturbation_changes_output(): d = scoring.make_shock("warm_ocean", init[-1], std); assert not np.allclose(eng.simulate(init,sc,10,d), base)
def test_deterministic_repeat(): two identical calls -> np.array_equal
```
```python
# tests/test_server.py (fastapi TestClient)
def test_health_ready(): r = client.post("/health"); assert r.json()["status"] == "ready"
def test_simulate_roundtrip(): r = client.post("/simulate", json={...lists..., "steps":10, "perturbation":None}); assert np.asarray(r.json()["rollout"]).shape == (10,6,32,36) and r.json()["inference_ms"] < 5000
```
- [ ] **Step 2:** Run `pytest tests/test_engine_contract.py tests/test_server.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement `twin/engine.py` and `serve.py`.
- [ ] **Step 4:** Run the tests (expect PASS). Then run `python serve.py --port 8000 &` and `python -m monsoon_r1.schema_validator http://localhost:8000`. Expect the validator to report success.
- [ ] **Step 5:** Commit `feat: deterministic baseline engine and contract server`. **The repo is now a valid, qualifying submission. Create the public GitHub repo and push now.**

---

### Task 3: Local judge — replicate the automated 70 points

**Files:**
- Create: `eval/__init__.py`, `eval/score_local.py`, `eval/RESULTS.md`
- Test: `tests/test_score_local.py`

**Interfaces:**
- Consumes: `Engine.simulate`, `train.data.load_dataset`, kit `monsoon_r1.scoring` (all scoring math comes from the kit, never re-implemented).
- Produces: `score_engine(engine, ds, windows: list[int], shock_window: int) -> dict` with keys `rmse_pts, csi_pts, blur_pts, causality_pts, auto_total` (max 70), `null_ok: bool`, `gate_passed: bool` (beats persistence at lead 4 + validity + one localised shock), `per_window`, `shocks` (kit `causality_checks` dicts keyed `"warm_ocean"`, `"monsoon_stall"`). CLI: `python -m eval.score_local --nc data/india_climate_train.nc --years 2020,2021 [--random 60]`.
  - The default `windows` are 5 named regimes picked by day index in 2020–21: monsoon onset (early June), heavy rain (mid-July), heatwave (late May), cyclone (Amphan, mid-May 2020), winter western disturbance (January). The shock window is the heavy-rain one. `--random N` adds N random windows for a less noisy mean.
  - Per-window SS = mean over channels of kit `skill_vs_best_ref(pred[leads], true[leads], persist, clim)["ss"]` at leads (1,4,8). Per-window CSI skill = kit `csi_skill` on tp at those leads. Points come from kit `forecast_points`, `anti_blur_points`, `causality_points`.
  - Climatology reference = `clim_window` from a climatology built on years ≤ 2019 only (no leakage). Persistence = last input day repeated.
  - This file must call `engine.simulate(...)` directly and must not contain the string `/simulate` (repo-scan rule).

- [ ] **Step 1: Write failing tests**

```python
def test_persistence_engine_scores_zero_rmse(): a stub engine that repeats the last day -> rmse_pts == 0 and gate_passed is False
def test_baseline_engine_passes_gate(): Engine(mode="baseline") -> gate_passed is True and 0 < auto_total <= 70
def test_null_shock_reported(): set(result["shocks"]) == {"warm_ocean", "monsoon_stall"} and result["null_ok"] is True
```
- [ ] **Step 2:** Run `pytest tests/test_score_local.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement `eval/score_local.py`, including a printed table: points per component and per-check booleans.
- [ ] **Step 4:** Tests PASS. Record the v0 numbers in `eval/RESULTS.md`. Expected ≈ rmse 19/30, csi 0/15, blur 10/10, causality ~7.5/15 (localised but no outward propagation).
- [ ] **Step 5:** Commit `feat: local replica of automated judge`.

---

### Task 4: Feature builder + TwinNet with a bounded light cone

**Files:**
- Create: `twin/features.py`, `twin/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `build_features(hist_anom: Tensor[B,3,6,H,W], static: Tensor[B,2,H,W], doy_sc: Tensor[B,2], clim_next: Tensor[B,6,H,W], lat: Tensor[H]) -> Tensor[B,29,H,W]`. Channel order: 18 history anomalies (oldest first, model space), 2 static, 2 doy sin/cos (for the *target* day) broadcast, 1 `sin(lat)` broadcast, 6 normalised target-day climatology.
  - `class TwinNet(nn.Module)`: `__init__(in_ch=29, width=128, n_blocks=3)`; `forward(x) -> (delta: Tensor[B,6,H,W], rain_logit: Tensor[B,1,H,W])`. Layout: 3×3 stem → `n_blocks` × [3×3 conv, GroupNorm(8), GELU, 1×1 conv, GELU, residual] → 3×3 head producing 7 channels. All 3×3 convs use `padding_mode="replicate"`. Receptive field radius = 1 + n_blocks + 1 = **5 cells**. The next anomaly is `hist_anom[:, -1] + delta`. The head is zero-initialised, so an untrained net equals anomaly persistence.

- [ ] **Step 1: Write failing tests**

```python
def test_output_shapes(): delta, logit = TwinNet()(torch.randn(2,29,32,36)); assert delta.shape==(2,6,32,36) and logit.shape==(2,1,32,36)
def test_receptive_field_is_5_cells(): net with randomised head; x1 = x0 + impulse on channel 0 at (16,18); d = |net(x1)[0]-net(x0)[0]|.sum(1); assert d[chebyshev_dist>5].max() == 0 and d[16,18] > 0
def test_param_budget(): sum(p.numel()) < 2_000_000
def test_zero_init_is_persistence(): delta from fresh net == 0
def test_feature_channel_count(): build_features(...).shape[1] == 29
```
- [ ] **Step 2:** Run `pytest tests/test_model.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement `twin/features.py` and `twin/model.py`.
- [ ] **Step 4:** Tests PASS.
- [ ] **Step 5:** Commit `feat: TwinNet local residual CNN with 5-cell light cone`.

---

### Task 5: Training data pipeline

**Files:**
- Modify: `train/data.py` (add splits + dataset)
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `load_dataset`, `to_model`, `clim.npy`, `norm.json`.
- Produces: `split_starts(ds, years: set[int], horizon: int) -> np.ndarray[int]`. Each start index `i` (last input day) has days `i-2 … i+horizon` all inside `years`. `class RolloutDataset(torch.utils.data.Dataset)` (`ds, starts, horizon, clim, norm`) whose `__getitem__` returns a dict of float32 tensors: `hist_anom [3,6,H,W]`, `static [2,H,W]`, `doy_sc_seq [horizon,2]` (target days), `clim_seq [horizon,6,H,W]` (model space), `target_anom [horizon,6,H,W]`, `target_heavy [horizon,1,H,W]` (physical tp > 10.0). Anomaly = `to_model(x) − to_model(clim)`.
  - Splits: train 2005–2019, validation 2020–2021, final fit 2005–2021.

- [ ] **Step 1: Write failing tests**

```python
def test_splits_disjoint(): windows from split_starts(ds,{2019},8) and split_starts(ds,{2020},8) touch disjoint day indices
def test_item_shapes(): item = RolloutDataset(..., horizon=8)[0]; item["target_anom"].shape == (8,6,32,36); item["hist_anom"].shape == (3,6,32,36)
def test_heavy_label_matches_physical(): target_heavy[:,0] == (ds.X[i+1:i+9,1] > 10.0)
def test_anomaly_reconstructs_state(): to_phys(target_anom + clim_seq) ≈ ds.X[i+1:i+9] (atol 1e-3 relative to std)
```
- [ ] **Step 2:** Run `pytest tests/test_data.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests PASS.
- [ ] **Step 5:** Commit `feat: rollout training dataset`.

---

### Task 6: Curriculum rollout training

**Files:**
- Create: `train/train.py`
- Test: `tests/test_train_smoke.py`

**Interfaces:**
- Consumes: `RolloutDataset`, `TwinNet`, `build_features`.
- Produces: `@dataclass TrainCfg(nc: Path, years: set[int], val_years: set[int], epochs: int = 30, max_horizon: int = 8, width: int = 128, n_blocks: int = 3, lr: float = 1e-3, batch: int = 32, seed: int = 0, out: Path)`, `train_model(cfg) -> dict` with `history["train_loss"]`, `history["val_rmse"]` (lists per epoch). CLI `python -m train.train --nc data/india_climate_train.nc --years 2005-2019 --val-years 2020-2021 --out runs/val/twin.pt`. The checkpoint is `{"state_dict", "meta": {"in_ch","width","n_blocks"}}` saved with `torch.save`. The engine loads it with `TwinNet(**meta).load_state_dict(...)`.
- Decisions:
  - Device MPS if available, else CPU. AdamW, cosine decay.
  - Rollout curriculum horizon by epoch fraction: 1 (first 15 %) → 2 → 4 → `max_horizon` (last 50 %). Predictions are fed back in (no teacher forcing beyond step 1).
  - Loss per step: lat-weighted MSE on anomalies (`cos(lat)` weights normalised to mean 1) + 0.3 × BCE(rain_logit, target_heavy, pos_weight 4). Step weights ×2 at leads 1, 4, 8, ×1 otherwise.
  - Robustness: Gaussian noise σ=0.05 (model space) on `hist_anom`. 10 % of batches also add a random localised box perturbation (one of the two kit shock recipes, or a random 6–12-cell box) to the last input day, so the net sees inconsistent day-3 vs day-2 states like the shock tests produce.
  - Validation each epoch: horizon-8 lat-weighted RMSE. Keep the best checkpoint.
  - Final model: retrain on 2005–2021 for the best epoch count → `twin/assets/twin.pt`.

- [ ] **Step 1: Write failing test**

```python
def test_smoke_two_epochs(tmp_path): hist = train_model(TrainCfg(nc=NC, years={2019}, val_years={2020}, epochs=2, max_horizon=2, width=16, out=tmp_path/"t.pt")); assert all(np.isfinite(hist["train_loss"])) and hist["train_loss"][-1] < hist["train_loss"][0] and (tmp_path/"t.pt").stat().st_size > 1024
```
- [ ] **Step 2:** Run `pytest tests/test_train_smoke.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement `train/train.py`.
- [ ] **Step 4:** The smoke test PASSES. Then run the full validation training. Acceptance: validation horizon-8 RMSE is lower than the damped baseline's in every channel.
- [ ] **Step 5:** Commit `feat: curriculum rollout training` (code only; `runs/` gitignored).

---

### Task 7: Engine v1 — TwinNet rollout + calibration

**Files:**
- Create: `twin/calibration.py`, `train/calibrate.py`
- Modify: `twin/engine.py` (net path), `tests/test_engine_contract.py` (parametrise over `"baseline"` and `"net"`)
- Test: `tests/test_calibration.py`, `tests/test_dynamics.py`

**Interfaces:**
- Consumes: `twin.pt` (Task 6), `score_engine` (Task 3).
- Produces:
  - `apply_calibration(roll: f32[S,6,H,W], clim: f32[S,6,H,W], rain_prob: f32[S,H,W], calib: dict) -> f32[S,6,H,W]`. Output = `clim + beta[k][c]·(roll − clim)` per lead k and channel c. Then tp = `max(tp, heavy_floor)` where `rain_prob[k] > tau[k]`. `calib.json` = `{"beta": [14][6] floats in [0,1], "tau": [14] floats, "heavy_floor": 10.5}`.
  - Calibration only touches the **returned copy**. The autoregressive loop always feeds back raw TwinNet states.
  - `train/calibrate.py --ckpt runs/val/twin.pt` fits `beta` per (lead, channel) by least squares on validation windows, clipped to [0,1]. It then picks `tau[k]` from the grid 0.20..0.70 (step 0.05) that maximises `rmse_pts + csi_pts` from `score_engine` on 120 random validation windows. Writes `twin/assets/calib.json`.
  - Engine `mode="net"`: `torch.set_num_threads(4)`, `torch.inference_mode()`, float32, CPU. `model_name="twin-net-v1"`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_calibration.py
def test_beta_one_tau_high_is_identity(): apply_calibration(roll, clim, p, {"beta": ones, "tau": [2.0]*14, "heavy_floor":10.5}) == roll
def test_beta_zero_is_climatology(): beta zeros, tau 2.0 -> == clim
def test_heavy_floor_applied(): p=1 everywhere, tau=0.5 -> out[:,1] >= 10.5
# tests/test_dynamics.py  (net engine, real validation window; uses kit causality_checks)
def test_warm_ocean_causality(): r = causality_checks(base, shocked, BOX_BAY_OF_BENGAL, std); assert r["nonzero"] and r["localized"] and r["propagates"] and r["stable"]
def test_monsoon_stall_causality(): same with BOX_ARABIAN_SEA
def test_stall_shock_january_nonzero(): January window -> r["nonzero"] and r["localized"]
def test_extreme_init_stays_valid(): init with tp=300 and msl-=3000 Pa inside the BoB box -> validity(out,14) == []
def test_anti_blur_day8(): variance_ratio(out[7], truth[7]) per channel within [0.4, 2.5]
def test_14_steps_under_1s(): wall time of simulate(...,14) < 1.0
```
- [ ] **Step 2:** Run `pytest tests/test_calibration.py tests/test_dynamics.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement calibration, the engine net path, and `train/calibrate.py`. Run the final fit (Task 6) → `twin.pt` → `python -m train.calibrate`.
- [ ] **Step 4:** All tests PASS, including the parametrised contract tests. Then run `python -m eval.score_local --random 60`. **Acceptance: rmse_pts ≥ 28, csi_pts ≥ 12, blur 10, causality 15.**
  - If CSI falls short, tune in this order: rain-head BCE weight, `tau` grid, `heavy_floor` 10.2–12.
  - If `propagates` fails, check day-4–8 outer energy and relax `beta` toward 1 for leads ≥ 4.
  - Record the numbers in `eval/RESULTS.md`.
- [ ] **Step 5:** Commit `feat: TwinNet engine with climatology blend and heavy-rain calibration` (include `twin.pt` and `calib.json`). Push.

---

### Task 8: Server hardening + offline run check

**Files:**
- Modify: `serve.py`
- Test: `tests/test_server.py` (extend), `tests/test_repo_scan.py`

**Interfaces:**
- Produces: `POST /climatology` body `{"doy_sincos":[s,c],"steps":int}` → `{"clim":[steps,6,32,36]}` (used by the dashboard). CORS middleware allows all origins (dashboard on another port). Bad input → HTTP 422 with a short message.

- [ ] **Step 1: Write failing tests**

```python
def test_bad_requests_return_422(): steps 0, steps 15, init shape [2,6,32,36], perturbation [6,32,35], string values -> each 422; then /health still "ready"
def test_climatology_endpoint(): steps 5 -> shape (5,6,32,36)
def test_cors_header(): OPTIONS preflight from http://localhost:5173 -> access-control-allow-origin present
# tests/test_repo_scan.py
def test_repo_scan_anti_cheat_clean(): r = monsoon_r1.repo_scan.scan(REPO); assert r["anti_cheat_points"] == 8 and not [f for f in r["flags"] if f["level"]=="critical"]
def test_inference_files_are_only_server_and_twin(): every path in r["inference_files"] is "serve.py" or starts with "twin/"
```
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests PASS. Then do the offline check:
  - Make a fresh clone: `git clone . /tmp/sub && python3 -m venv /tmp/subenv && /tmp/subenv/bin/pip install -r /tmp/sub/requirements.txt`.
  - Turn Wi-Fi off and run `cd /tmp/sub && /tmp/subenv/bin/python serve.py --port 8000`.
  - `python -m monsoon_r1.schema_validator http://localhost:8000` must pass, and `/health` must be ready within 120 s.
- [ ] **Step 5:** Commit `feat: harden server, climatology endpoint, CORS`.

---

### Task 9: Dashboard — live map, timeline, shock painter

**Files:**
- Create: `dashboard/` (`npm create vite@latest dashboard -- --template react-ts`), `dashboard/src/api.ts`, `dashboard/src/grid.ts`, `dashboard/src/shocks.ts`, `dashboard/src/components/{MapCanvas,Timeline,ShockPainter,CompareView}.tsx`, `dashboard/public/geo/india_states.geojson`, `train/export_scenarios.py`, `dashboard/public/scenarios/*.json`, `tests/test_fixtures_export.py` (writes `dashboard/src/__fixtures__/shocks.json` from kit `make_shock` + `box_mask` on a real window)
- Test: `dashboard/src/*.test.ts` (vitest)

**Interfaces:**
- Consumes: `/simulate`, `/climatology` (Task 8).
- Produces:
  - `api.ts`: `simulate(req: SimRequest, signal?): Promise<SimResult>` and `climatology(doySincos, steps)`. Base URL comes from `VITE_TWIN_URL` (default `http://localhost:8000`). Rejects on non-200 or an 8 s timeout.
  - `grid.ts`: `LAT`, `LON`, `cellIndex(lat, lon) -> [i, j] | null`, `boxMask(box) -> boolean[32][36]` (identical semantics to kit `box_mask`).
  - `shocks.ts`: `type ShockSpec = {channel: 0..5, op: "add" | "scale", value: number, region: {kind: "box", box: [la0,la1,lo0,lo1]} | {kind: "brush", cells: [i,j][]}}`. `buildPerturbation(specs: ShockSpec[], last: Float32Array /*6*32*36*/) -> number[][][]`. "scale" means `value × current field`, so −0.4 = monsoon stall. Presets `WARM_OCEAN` (two specs) and `MONSOON_STALL` (two specs) reproduce kit `make_shock` exactly.
  - Scenarios: `python -m train.export_scenarios` writes 6 named windows (onset, heavy rain, heatwave, cyclone Amphan, Tauktae, winter WD) as `{name, doy_sincos, init_states, truth[10]}`. These are dashboard demo inputs only; the server never reads them.
  - Map: canvas heatmap of a 32×36 field projected with d3-geo (`geoMercator` fitted to the grid extent), state outlines from Natural Earth admin-1, using the **India point-of-view** admin-0 boundaries (`ne_10m_admin_0_countries_ind`) for the national outline. Views: Prime / Multiverse / Difference (diverging colour scale), channel selector, day slider 1–10 with play. Every map draws only from the latest live response, and the result is cleared when a request is in flight or fails.
- [ ] **Step 1: Write failing tests**

```ts
test("WARM_OCEAN matches kit make_shock", ...)        // buildPerturbation(WARM_OCEAN, last) equals fixture warm_ocean (tol 1e-5)
test("MONSOON_STALL matches kit make_shock", ...)
test("boxMask matches kit box_mask", ...)              // cell-by-cell equal to fixture masks for both boxes
test("simulateClient rejects on non-200 and clears result", ...)  // mocked fetch 500 -> promise rejects; store.result === null
```
- [ ] **Step 2:** Run `pytest tests/test_fixtures_export.py && cd dashboard && npx vitest run`. Expect vitest to FAIL.
- [ ] **Step 3:** Implement. Run the dashboard with `npm run dev` against the live server.
- [ ] **Step 4:** vitest PASSES. Manual check: pick the heavy-rain scenario, paint a +3 K box over the Bay of Bengal, and confirm the Difference view shows a response that starts local and spreads by day 4–8. Take a screenshot for the brief.
- [ ] **Step 5:** Commit `feat: live dashboard with shock painter`.

---

### Task 10: Impact module — Kharif Monsoon Stress Co-pilot

**Files:**
- Create: `dashboard/src/impact/{stateMasks,indices,coPilot}.ts`, `dashboard/src/components/ImpactPanel.tsx`
- Test: `dashboard/src/impact/*.test.ts`

**Interfaces:**
- Consumes: rollout + climatology from `api.ts`, state GeoJSON.
- Produces:
  - `stateMasks(geo) -> Map<string, Uint8Array /*1152*/>`: cell centres via `d3.geoContains`.
  - `rainDeparturePct(tp: Float32Array[], climTp: Float32Array[], mask) -> number` over the rollout days.
  - `imdCategory(pct) -> "Large Excess" | "Excess" | "Normal" | "Deficient" | "Large Deficient"`. IMD bands: ≥ +60, +20..+59, −19..+19, −20..−59, ≤ −60.
  - `heatStressDays(t2m, climT2m, mask) -> number`: days with state-mean t2m anomaly ≥ 4.5 K. This is the IMD heatwave departure criterion applied to daily-mean temperature, and is documented as a proxy.
  - `coPilot(prime, multiverse) -> Advisory[]`: per state, Prime vs Multiverse category + heat days, flagged when the category worsens. Each advisory has a short template sentence, e.g. "Weaker Arabian Sea winds shift Maharashtra from Normal to Deficient rainfall over the next 10 days; delay sowing of rain-fed soybean." Templates are rule-based text, no LLM.
  - `ImpactPanel`: table plus a choropleth of the category shift, recomputed from every live response.
- [ ] **Step 1: Write failing tests**

```ts
test("imdCategory boundaries", ...)   // 60->"Large Excess", 59.9->"Excess", 19->"Normal", -20->"Deficient", -60->"Large Deficient"
test("rainDeparturePct zero when equal to clim", ...)
test("heatStressDays counts only >=4.5K days", ...)
test("coPilot flags worsening only", ...)
test("stateMasks: Kerala contains the cell at (10.5, 76.5)", ...)
```
- [ ] **Step 2:** Run `npx vitest run src/impact`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests PASS. Demo check: with the monsoon_stall preset on the onset scenario, at least one western state changes category, or the panel says plainly that there is no change.
- [ ] **Step 5:** Commit `feat: Kharif monsoon stress co-pilot impact module`.

---

### Task 11: Ensemble uncertainty (stretch — only after Task 10 is green)

**Files:**
- Create: `dashboard/src/ensemble.ts`, `dashboard/src/components/UncertaintyView.tsx`
- Test: `dashboard/src/ensemble.test.ts`

**Interfaces:**
- Produces: `runEnsemble(base: SimRequest, n = 8, sigmaFrac = 0.05, seed = 0): Promise<{mean, spread, pHeavy}>`. Members add spatially smoothed (3×3 box blur) Gaussian noise of `sigmaFrac × channel std` (from `stats.json`) to the last input day as a `perturbation`. Each member is its own deterministic `/simulate` call. The server stays deterministic. Views: spread map and P(tp > 10 mm/day).
- [ ] **Step 1:** Failing tests: `same seed -> identical member perturbations` and `n members -> n requests issued` (mocked fetch).
- [ ] **Step 2:** Run `npx vitest run src/ensemble.test.ts`. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** PASS, and 8 members finish in < 5 s against the local server.
- [ ] **Step 5:** Commit `feat: ensemble uncertainty view`.

---

### Task 12: Submission hardening + 2-page brief

**Files:**
- Create: `README.md` (setup, `scripts/get_kit.sh`, train → assets → calibrate → serve → dashboard, model card, limitations), `brief/brief.md`, `brief/brief.pdf`
- Modify: `tests/test_repo_scan.py`
- Test: `tests/test_repo_scan.py::test_full_repo_score`

- [ ] **Step 1: Failing test:** `def test_full_repo_score(): r = scan(REPO); assert r["points"] == 15.0 and all(r["health"].values())`. Also assert `Engine().model_name == "twin-net-v1"`, so the baseline fallback can't ship by accident.
- [ ] **Step 2:** Run `pytest tests/test_repo_scan.py -v`. Expect FAIL until the README exists.
- [ ] **Step 3:** Write the README. Write the brief:
  - **Page 1:** TwinNet design; how drift is prevented (multi-step curriculum, anomaly-residual form, climatology anchoring, input noise); how blur is prevented (deterministic single member, variance-ratio check); the 5-cell/day light cone; calibration; the `eval/RESULTS.md` table vs persistence/climatology; failure modes (2023–24 warming shift outside training years, cyclone tracks under-resolved at 1°, 10 mm threshold dependence, edge cells with replicate padding).
  - **Page 2:** dashboard screenshots (Prime/Multiverse/Difference), shock painter, Kharif co-pilot example, ensemble view.
  - Export to PDF and confirm it is ≤ 2 pages.
- [ ] **Step 4:** Run the full gate:
  - `pytest -q` all PASS.
  - `cd dashboard && npx vitest run && npm run build` PASS.
  - Fresh-clone offline run + schema validator PASS (Task 8 Step 4).
  - `python -m eval.score_local --random 60` meets the Task 7 acceptance numbers.
  - `du -sh .git` < 100 MB.
- [ ] **Step 5:** Commit `docs: README and project brief`. Push, and tag `submission`. Before the deadline, confirm on github.com that the repo is public and that `twin/assets/twin.pt` is a real binary, not an LFS pointer.

---

## Desk-review prep (no code)

- Live shock rehearsal: judges pick a new region/channel on the spot. Practise 3 unseen shocks (heat dome over Rajasthan, moisture surge over Kerala coast, negative msl anomaly in the Bay of Bengal = proto-cyclone) and know what physical answer to expect.
- Know the limits: 1° resolution, daily means only, no Tmax/Tmin, trained on 2005–2021 only, deterministic model (uncertainty only via the ensemble view).
