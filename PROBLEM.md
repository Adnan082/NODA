# PROBLEM.md — The question and where it stands

This file explains the question NODA asks and records each hypothesis with its outcome.
[README.md](README.md) reports the experiments. The original version of this file, dated
27 July 2026, stated several expected results as findings. Those statements are now listed
below as hypotheses.

## The question

When every ensemble member is forecast by the same neural network, does error build up
through the assimilation loop while ensemble spread fails to show it?

## Background

**The state.** A 128 × 128 vorticity field has 16,384 values. We observe about 200 of
them, with noise.

**The loop.** An ensemble Kalman filter forecasts a set of plausible fields, compares them
with new observations, corrects them, and repeats. Correlations across the ensemble let a
sensor influence nearby cells that have none. This is an established method, and NODA does
not claim to have invented it.

**Spread as uncertainty.** The filter estimates its uncertainty from disagreement between
members. If the ensemble is well calibrated, spread matches the error of the ensemble mean
on average.

**The surrogate.** Numerical forecasts can be expensive, so a neural network may replace
the solver. In NODA's own benchmark the network was 1.2–1.7× faster per cycle on CPU.

**The concern.** Write the network's forecast error for member *i* as a part common to all
members plus a part that differs between them. The common part shifts the ensemble mean
without changing the spread. A single deterministic network could therefore leave the
filter overconfident. How much of the error is common, and how it interacts with
initialisation, inflation and localisation, has to be measured. A network's error can
depend on the state, so not all of it is shared. Numerical models can also have shared
errors.

## Hypotheses and outcomes

Hypotheses were recorded on 27 July 2026. Outcomes are as of the audit on
19 December 2026, and all come from the pre-fix code.

| # | Hypothesis | Outcome |
|---|---|---|
| H1 | A filter driven by one shared network is overconfident | **Unresolved.** The reported gap (0.207 vs 0.998) mostly reflects larger error under equal deflation. With factor 1.0 the network's ratio was 1.25. One exploratory run on turbulent frames is consistent with H1 but has not been replicated. |
| H2 | Inflation improves the calibration number but not accuracy | **Not tested.** The selected factor was 1.0. Factors above 1 destabilised the filter. |
| H3 | Several independently trained networks restore calibration and improve accuracy | **Not supported.** The reported run gave a ratio of 0.180 and 41% higher RMSE than one network. The cause is unresolved. |
| H4 | A PDE residual detects when the flow leaves the training regime | **Not supported.** It separated one abrupt splice, but same-regime splices scored the same. The residual also had an advection sign error. |
| H5 | Falling back to the numerical solver restores accuracy | **Not supported.** RMSE did not improve, even with the correct solver in the audit. |
| H6 | Assimilation keeps the surrogate close to the truth | **Not supported.** RMSE at cycle 70 was 1.016 with sensors and 1.034 without. In a longer run the filter diverged. |

The surrogate results also depend on checkpoints trained with a gradient bug, so all of
these need to be repeated.

## What the residual check can and cannot do

The residual measures how well a forecast step satisfies the assumed equation. It uses no
network weights. It still depends on the assumed equation and its parameters, the time
step, the discretisation, and the quality of the filter state it is given. It is one
diagnostic with its own blind spots, and must be compared with simpler signals such as
observation-minus-forecast error.

## What is borrowed and what is NODA's

- **Borrowed:** the solver (jax-cfd), the Fourier Neural Operator architecture, the
  ensemble Kalman filter, localisation, inflation, the calibration metrics, and the idea
  that model error can be missing from ensemble spread.
- **Closest precedent:** Kotsuki et al. (2025) cycled an ensemble Kalman filter with the AI
  weather model ClimaX and found weaker error growth and a need for higher inflation.
- **NODA's aim:** a small controlled benchmark that separates the effects of shared
  forecast error, initialisation and repeated deflation on calibration. This is not yet
  complete.

## The physical setup

Two-dimensional forced flow (Kolmogorov forcing) on a periodic 128 × 128 grid, in
vorticity form: the flow carries vorticity, viscosity and drag damp it, and a fixed forcing
drives it. The flow develops from small random noise through a laminar striped phase and
later breaks up. The reported experiments fall in the laminar phase. Results here do not
transfer directly to weather or other systems.
