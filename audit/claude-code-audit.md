# NODA audit (Claude Code, 19 December 2026)

Line numbers refer to commit `5b240e5`. Scripts and logs are in `scratch/`. Numbers
below come from single runs unless stated otherwise. This is the technical part of the
audit; one correction made after the audit is recorded at the end.

**Verdict:** the headline results do not survive as stated. The EnKF update and the
metric formulas are correct. The experiments around them do not measure what the README
said they measured.

## Main findings

**1. The test window is laminar.** In cycles 0-70 about 100% of the variance is in the
single forced k=4 mode; the flow breaks up around frames 200-300. The four test
trajectories are near-copies in this window (RMSE between two of them: 0.08 at cycle 70).
See `../legacy/ood_field_check.png`.

| RMSE at cycle 70 | Value |
|---|---|
| Training-set mean at the same frame (no sensors, no filter) | 0.071 |
| Numerical EnKF (A) | 0.116 |
| Numerical solver, no sensors | 0.116 |
| Surrogate EnKF (B / C) | 1.016 / 1.005 |
| Surrogate, no sensors | 1.034 |
| Static climatology | 2.59 |

**2. The control is a collapsed filter.** With a 0.76 anomaly multiplier, A's spread goes
0.743 -> 0.003 (cycle 20) -> 0.000 (cycle 35). In cycles 36-70 the spread-skill ratio of
both A and B is 0.000 and every truth value falls outside the ensemble. The pooled 0.998
comes from combining the large starting spread with later errors.

**3. "~5x overconfident" restates the accuracy gap.** A and B have almost the same pooled
spread (0.131 and 0.139). Their ratios differ by 4.8x because their pooled RMSEs differ
by 5.1x.

**4. Config C has no inflation.** Its selected factor is 1.0, a no-op, while B ("noinfl")
is deflated by 24% every cycle. With factor 1.0 the surrogate scores 1.25, slightly
underconfident. B at 1.05 and 1.10 gives RMSE 1.99 and 10.5.

**5. AUC 0.971 is 34/35 and detects the splice, not the regime.** Cycle 35's residual is
computed before any OOD observation is assimilated, so its label is one cycle early.

| Splice into | Regime | AUC |
|---|---|---|
| OOD trajectory (reported experiment) | new | 0.9714 |
| Another test trajectory, frame 350 | same | 0.9714 |
| Another test trajectory, frame 200 | same | 0.9714 |
| Another test trajectory, matching frame | same | 0.0008 |

Observation-minus-forecast error alone scores 1.0 on the OOD case.

**6. The residual has an advection sign error.** `solver.py:119` gives velocity with the
opposite sign to jax-cfd (correlation -1.0).

| Residual on true solver output | Current code | Sign corrected |
|---|---|---|
| Frame 0 (laminar) | 0.204 | 0.032 |
| Frame 200 | 2.13 | 0.037 |
| Frame 450 (turbulent) | 2.00 | 0.383 |

Correcting it does not change the AUC, because small-scale ensemble noise dominates the
residual during assimilation.

## Bugs

| ID | Severity | Location | Problem |
|---|---|---|---|
| B1 | critical | `physics/solver.py:119-121` | advection sign reversed in the residual |
| B2 | critical | `eval/calibration.py:56,65,104-105,181` | B is deflated and C is a no-op; labels are wrong |
| B3 | critical | `configs/data/default.yaml:2`, `data/generate.py:33` | burn-in too short; window is laminar |
| B4 | major | `eval/ood.py:124,163-164` | OOD label one cycle early |
| B5 | major | `Dockerfile:26`, `.dockerignore:1`, `test_reproducibility.py:84`, `test_benchmark.py:20` | two tests fail without `.git` and data (reproduced in an exported tree, not a Docker build) |
| B6 | minor | `physics/solver.py:92-93`, `physics/residual.py:65-71` | called "identical" to the solver but lacks its 2/3 filter |
| B7 | minor | `test_residual.py:11-31` | weak 32x32 test flow hides B1 |

## Weaknesses

| ID | Severity | Location | Problem |
|---|---|---|---|
| W1 | critical | `eval/calibration.py:143-151` | spin-up included in pooled metrics |
| W2 | critical | `eval/calibration.py:100-112` | no climatology or no-sensor baseline |
| W3 | critical | `eval/ood.py:119-123` | no same-regime splice control |
| W4 | major | `eval/calibration.py:125,128` | one trajectory, seed and mask; no intervals; runs not paired |
| W5 | major | `eval/calibration.py:145-146` | RMSE is final-cycle, spread-skill is pooled |
| W6 | major | `eval/calibration.py:91-97` | networks selected on the test set |
| W7 | major | `eval/calibration.py:58-65,156-167` | inflation tuned on the evaluation trajectory |
| W8 | major | `configs/data/default.yaml:17-29` | OOD shift strengthened after a weak result |
| W9 | major | `eval/ood.py:260-267,296` | threshold calibrated on cycles later used as negatives; AUC scores the raw residual, not the trigger |
| W10 | major | `eval/ood.py:54-60` | only 35 autocorrelated negatives |
| W11 | major | `configs/da/default.yaml:25` | radius 4 leaves 55% of cells with no sensor influence |
| W12 | major | `eval/calibration.py:130` | ensemble starts at truth plus noise |
| W13 | major | `eval/divergence.py:56-74` | no EnKF curve in Experiment 1 |
| W14 | minor | `eval/benchmark.py:74-77` | one timing per point; $0.10/h is assumed |
| W15 | minor | `eval/metrics.py:30` | CRPS implemented but unreported; no conformal or coverage code |

## Other checks

- **Experiment 2 vs 3 RMSE (0.083 vs 0.116):** mostly random noise. At 0.76, changing only
  the seed gave 0.081, 0.083 and 0.100.
- **D vs B:** B uses the best single network. Alone at 0.76, seeds 0, 2, 3, 1, 7 end at
  RMSE 1.02, 1.12, 2.34, 4.01, 4.41. No wiring bug was found.
- **Fallback:** with the true OOD solver RMSE was still 10.24, against 10.30 with the
  training-regime solver. Predicting zero would score about 8.8.
- **Long run:** the trigger fired on 383 of 450 in-distribution cycles, from cycle 97.
  Many were justified, because the surrogate filter itself diverged.
- **Regime sensitivity:** with the sign corrected, true OOD data scores 0.52 under the
  training parameters and 0.53 under its own.

## Turbulent window (frame 300, factor 1.0, one run)

| Config | Late spread-skill | Final RMSE |
|---|---|---|
| A numerical | 2.97 | 0.34 (0.50 without sensors) |
| B one FNO | 0.064 | 17.2 |
| D five FNOs | 0.71 | 11.8 |

Consistent with the original hypothesis but not evidence for it on its own. Both
surrogate filters are worse than climatology (about 6.6), and the FNO barely beats
persistence here (one-step error 1.02 vs 1.04).

## Correction after the audit

This audit missed a training problem reported by the second, independent audit: complex
gradients are not conjugated before the Adam update (`models/train.py`). If confirmed, it
affects every existing FNO checkpoint and therefore every surrogate result above.
