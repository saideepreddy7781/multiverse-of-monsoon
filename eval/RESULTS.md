# Local judge results (eval/score_local.py, kit scoring functions, held-out 2020-21)

## v0 — damped-anomaly baseline (Task 3)

### damped-anomaly-baseline: 5 named windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.130) | 30.0 / 30 |
| heavy-rain CSI (mean skill 0.066) | 9.9 / 15 |
| anti-blur (day-8 var ratios [1.01, 0.26, 0.68, 0.61, 0.8, 0.89]) | 9.4 / 10 |
| causality (null ok: True) | 11.2 / 15 |
| **automated total** | **60.6 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000
### damped-anomaly-baseline: 60 random windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.087) | 21.8 / 30 |
| heavy-rain CSI (mean skill 0.000) | 0.0 / 15 |
| anti-blur (day-8 var ratios [0.99, 0.6, 0.79, 0.72, 0.86, 0.93]) | 10.0 / 10 |
| causality (null ok: True) | 11.2 / 15 |
| **automated total** | **43.1 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000

## v1a — TwinNet width 64, trained 2005-2019 WITH random-box shock augmentation (honest held-out: <=2019 climatology, calibrated)

### twin-net-v1: 5 named windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.142) | 30.0 / 30 |
| heavy-rain CSI (mean skill 0.049) | 7.4 / 15 |
| anti-blur (day-8 var ratios [1.03, 0.25, 0.72, 0.63, 0.88, 0.86]) | 9.4 / 10 |
| causality (null ok: True) | 13.1 / 15 |
| **automated total** | **59.9 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 0.97) propagates=True stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000
### twin-net-v1: 60 random windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.096) | 24.0 / 30 |
| heavy-rain CSI (mean skill 0.081) | 12.2 / 15 |
| anti-blur (day-8 var ratios [1.01, 0.54, 0.8, 0.77, 0.91, 0.87]) | 10.0 / 10 |
| causality (null ok: True) | 13.1 / 15 |
| **automated total** | **59.3 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 0.97) propagates=True stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000

Finding: monsoon_stall fails 'propagates' — out-of-box energy late = 0.6 % of peak (< 2 %). Cause: augmentation with unchanged targets taught the net to erase shocks. Fixed in v1b (augmentation off).
