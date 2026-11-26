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

Finding: monsoon_stall fails 'propagates': late out-of-box energy is 0.6 % of peak (< the judge's 2 %). Hypothesis was that
shock augmentation taught the net to erase shocks; v1b below refutes it.

## v1b — judge-aligned loss, augmentation OFF, input noise OFF (same honest held-out protocol; run crashed on MPS at epoch 12, best-so-far checkpoint scored)

## twin-net-v1: 5 named windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.130) | 30.0 / 30 |
| heavy-rain CSI (mean skill 0.025) | 3.7 / 15 |
| anti-blur (day-8 var ratios [1.0, 0.24, 0.74, 0.63, 0.82, 0.89]) | 9.3 / 10 |
| causality (null ok: True) | 13.1 / 15 |
| **automated total** | **56.2 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 0.98) propagates=True stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000
## twin-net-v1: 60 random windows

| component | points |
|---|---|
| RMSE skill (mean SS 0.094) | 23.4 / 30 |
| heavy-rain CSI (mean skill 0.076) | 11.4 / 15 |
| anti-blur (day-8 var ratios [0.99, 0.55, 0.77, 0.71, 0.87, 0.91]) | 10.0 / 10 |
| causality (null ok: True) | 13.1 / 15 |
| **automated total** | **57.9 / 70** |

gate passed: True

- warm_ocean: nonzero=True localized=True (day-1 near 0.98) propagates=True stable=True far_frac_max=0.000
- monsoon_stall: nonzero=True localized=True (day-1 near 1.00) propagates=False stable=True far_frac_max=0.000

Result: worse than v1a on both sets (57.9 vs 59.3 random, 56.2 vs 59.9 named) and monsoon_stall still does not propagate.
Applying the shock to all three history days instead of the last one did not change it either. The −40 % wind anomaly
relaxes within ~2 days (physically plausible: wind anomalies decorrelate fast), and whether its far-field echo clears 2 %
depends on the window (it passes for some 2020–21 starts).

## Shipped: v1a (`twin/assets/twin.pt` = the checkpoint above, trained 2005–2019, + its `calib.json`)

Honest held-out estimate: **59.3 / 70** on 60 random 2020–21 windows (59.9 on the 5 named ones). `scripts/check_submission.sh`
also prints a score with the production climatology, which includes 2020–21 and is therefore optimistic (64.9 / 70); it is
a regression check, not an estimate.
