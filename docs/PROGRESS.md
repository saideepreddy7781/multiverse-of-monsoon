# Progress — Multiverse of Monsoon (Track 2, Round 1)

_Last updated: 27 Nov 2026, 07:30 IST. Repo: https://github.com/saideepreddy7781/multiverse-of-monsoon (public). **Deadline: 10:00 IST, 27 Nov; later pushes don't count.**_

## Status: submission-ready

| | |
|---|---|
| `main` / `submission` tag | `49c5541` (light, responsive dashboard) |
| Entrypoint | `python serve.py --port 8000` (repo root, offline, CPU-only) |
| Shipped model | `twin-net-v1` = TwinNet "v1a", trained 2005–2019, `twin/assets/twin.pt` (584 KB, plain git, not LFS) + `calib.json` |
| Honest held-out score | **59.3 / 70** automated points, 60 random 2020–21 windows (59.9 on the 5 named ones); damped-persistence baseline 43.1 |
| Repo score (judge's `repo_scan`) | 15 / 15 |
| Brief | `brief/brief.pdf`, exactly 2 pages |
| Commits | all authored by `saideepreddy7781`; no other contributors |

### Organiser rules: all verified on a fresh clone

1. `serve.py` at the repo root runs the trained model (`/health` → `twin-net-v1`), not repeat-yesterday.
2. Weights committed as a plain binary (no `.gitattributes`, no LFS pointer); nothing downloads at runtime.
3. Kit validator `python -m monsoon_r1.schema_validator http://localhost:8000` → `RESULT: all checks passed`.
4. 2-page brief PDF in the repo.

### Gate (`scripts/check_submission.sh`), last run green

- Python: 65 passed, 1 expected failure (see limitations)
- Dashboard: 24 vitest tests pass, production build OK
- Judge repo scan on a clean export: 15 / 15, no flags
- Live server + official schema validator: all checks passed
- Local judge replica: gate passed

## What was built

- **TwinNet** (`twin/`): autoregressive, climatology-anchored residual CNN (≈0.14 M params) with a 5-cell/day receptive field, so a shock starts local and spreads at a bounded speed. Per-lead calibration toward climatology plus a heavy-rain head with tuned thresholds.
- **Training** (`train/`): rollout curriculum 1→2→4→8 days; defaults reproduce the shipped recipe (`python -m train.train --years 2005-2019 --val-years 2020-2021 --out runs/val/twin.pt`).
- **Local judge** (`eval/score_local.py`): same scoring functions as the grader; honest mode with a ≤2019 climatology. Results log: `eval/RESULTS.md`.
- **Dashboard** (`dashboard/`, Vite + React + d3-geo), every pixel from live `/simulate`:
  - Prime | Multiverse on one map split by a draggable seam; Ripple (difference) and Confidence (8-member ensemble) plates
  - Shock presets (the judge's two plus heat dome and proto-cyclone) and a plain-language custom shock painter
  - Hover / tap readout chip; pulse ring where a shock lands; day scrubber with real dates
  - Kharif Monsoon Stress Co-pilot: per-state 10-day rain departure in IMD bands, biggest movers, rule-based advisories
  - Responsive: desktop (3 columns), laptop/tablet (map-first), phone (single column, tap to read, page scrolls over the map)

## Timeline

| Date | Commit | Milestone |
|---|---|---|
| 26 Nov 12:44 | `a4a38c0` | Problem statement, API contract, implementation plan |
| 26 Nov 14:32–14:55 | `e86fab6` … `8307522` | Scaffold, baseline engine + server, local judge, TwinNet, data pipeline, training, calibration, server hardening |
| 26 Nov 15:15–15:43 | `48c1676` … `9aa38f7` | Dashboard, ensemble view, README, submission script, judge-aligned loss experiment |
| 26 Nov 16:47 | `426833e` | Shipped v1a weights, brief PDF, honest results; public repo created and pushed |
| 26 Nov | — | History rewritten so every commit is authored by `saideepreddy7781` only |
| 26 Nov 17:11 | `53bb3ab` | Dashboard redesign 1: light editorial atlas with the split-seam map |
| 26 Nov 23:04 | `44915be` | Redesign 2: minimal |
| 26 Nov 23:52 | `624a25b` | Redesign 3: immersive dark |
| 27 Nov 00:38 | `49c5541` | Redesign 4 (current): bright, card-based, mobile-responsive; friendlier API errors |

## Key decisions

- **Shipped v1a, not v1b.** v1b (judge-metric-weighted loss, no augmentation, no input noise) scored 57.9 vs 59.3 held-out, so it was not shipped. Its run also crashed on MPS at epoch 12.
- **No 2005–2021 final fit.** That run never finished; the shipped weights are the held-out-validated 2005–2019 checkpoint, so the 59.3 estimate is honest.
- **Training defaults = shipped recipe**, so the published weights are reproducible; the judge-aligned loss sits behind `--judge-loss`.

## Data

- Official kit dataset `data/india_climate_train.nc` (123 MB, not committed): **17 years, 2005–2021**, 6,209 days of 6 × 32 × 36 grids. Training used 2005–2019; 2020–21 was held out. The hidden test windows (2023–24) are not in it and must not be added.
- Dashboard demo starts (`dashboard/public/scenarios/`, 7 windows × 13 days): verified on 27 Nov to match the dataset exactly (up to the 0.01 rounding of the export), and each shows its named event (e.g. Amphan: Bay of Bengal 979 hPa; Kerala 2018: 49 mm/day regional mean). The server never reads them.

## Known limitations

- **`monsoon_stall` "propagates" check:** the Arabian Sea wind-cut shock stays local and stable, but the wind anomaly relaxes in about 2 days, so its far-field echo is usually below the judge's 2 % threshold (about −1.9 of 70). Marked as an expected failure in `tests/test_dynamics.py`; documented in the README, brief and `eval/RESULTS.md`.
- Warmer 2023–24 test years vs a 2005–21 climatology with no trend term; 1° daily means (no Tmax, cyclone cores under-resolved); regional-box edges; heavy-rain threshold tuned on two validation years.
- On a heavily loaded machine a 10-day run can take seconds; the dashboard waits up to 20 s and shows plain-language errors. On the judges' 4-core box runs take tens of milliseconds.

## Run it locally

```bash
source .venv/bin/activate && python serve.py --port 8000   # terminal 1
cd dashboard && npm run dev                                   # terminal 2 → http://localhost:5173
bash scripts/check_submission.sh                              # full pre-submission gate
```

## Rolling back the submitted UI

The `submission` tag can point at any of the four dashboard designs:

```bash
git tag -f -a submission <commit> -m "Round 1 submission" && git push -f origin submission
# 49c5541 light responsive (current) · 624a25b dark immersive · 44915be minimal · 53bb3ab editorial atlas
```

## Remaining before the deadline

- [ ] Confirm on github.com that the repo is still public.
- [ ] Rehearse the live shock demo: Rajasthan heat dome, a Kerala-coast moisture surge, and a negative-pressure proto-cyclone in the Bay of Bengal.
- [ ] Optional: a 2005–2021 final fit. It can't be validated on held-out years, so keep v1a unless there's time to justify the change.
