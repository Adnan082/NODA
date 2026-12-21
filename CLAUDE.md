# CLAUDE.md — NODA

> Read this fully before writing code. This project asks one scientific question.
> Everything here serves answering it honestly, including when the answer is negative.
>
> **Status (December 2026):** under revision after an audit. See `audit/` and the
> hypothesis register in `PROBLEM.md`. Results in `legacy/` come from pre-fix code.

---

## 1. The question (memorise this)

When every ensemble member is forecast by the same neural network, does error build up
through the EnKF loop while ensemble spread fails to show it?

An ensemble Kalman filter estimates its uncertainty from how much its members disagree.
Split the surrogate's forecast error for member i into a part common to all members and a
part that differs between them:

- The **common** part shifts the ensemble mean and leaves the spread unchanged.
- The **member-dependent** part can change the spread, because the error of one network
  still depends on the state it is given.

So a shared surrogate *may* leave the filter overconfident. How large the common part is,
and whether it accumulates over cycles, must be measured, not assumed. Shared error is not
unique to neural networks.

### Hypotheses, not facts

- **Inflation** widens spread around the ensemble mean. It may not correct a shared
  directional error. This has not been tested yet: the reported "inflated" run used 1.0.
- **Multi-surrogate ensembles** may make some model error visible as spread. The reported
  run did not support this, and the networks' errors were correlated.
- **The PDE residual** uses no network weights, but it depends on the assumed equation,
  parameters and filter state. Always compare it with observation-minus-forecast error.

---

## 2. What the system is

An offline research benchmark. It estimates a full 2D forced vorticity field
(128x128 = 16,384 unknowns) from ~200 sparse noisy point sensors (~1.2% coverage), using
an ensemble Kalman filter whose forecast model is a Fourier Neural Operator instead of a
numerical solver.

It additionally:
- measures whether ensemble spread matches analysis error (it does not yet report
  calibrated uncertainty),
- computes a PDE residual for each forecast,
- can fall back to the numerical solver when the residual check fires.

Conformal prediction, coverage and a streaming service are **not implemented**.

**Why a surrogate at all:** the numerical solver takes 20 internal steps per assimilation
interval for every member, and the surrogate takes one forward pass. The hope is to buy a
larger N or more frequent assimilation. The measured CPU speed-up is only 1.2-1.7x and has
not yet bought accuracy.

**Why DA:** observations can limit forecast error, but they do not guarantee it. Surrogate
error **can compound through the loop**, because each analysis starts the next forecast and
cells away from sensors get no direct correction. In the audit, the surrogate filter was
barely better than a free run at cycle 70 and diverged in a longer run. Whether and how
error builds up is the research question, so never assume it does not.

---

## 3. The four experiments = the deliverable

The "Hypothesis" column states what each experiment tests, not what was found. Current
outcomes are in `PROBLEM.md`.

| # | Name | Hypothesis | Key output |
|---|---|---|---|
| 1 | `necessity` | A free-running surrogate diverges; assimilation limits its error | Divergence-vs-time curve, both |
| 2 | `equivalence` | The surrogate EnKF approaches numerical accuracy at lower cost per cycle | Accuracy + **cost/latency table**, ensemble-size scaling |
| 3 | `calibration` | **THE CORE QUESTION.** Spread under-represents error when one surrogate is shared | RMSE and spread per cycle, rank-histogram tails, CRPS |
| 4 | `ood` | The residual detects a regime change better than innovations do; fallback recovers accuracy | False alarms per 100 cycles, delay, AUROC, same-regime control |

**Experiment 3 is the core.** Experiments 1, 2, 4 are supporting. If time is short,
protect 3. Prioritise in this order: 3 > 2 > 4 > 1.

### Experiment 3 design (be precise here)

Run every configuration as a **paired** case: same trajectory, start time, sensor mask,
initial ensemble, observations and perturbation keys.

| Config | Forward model | Anomaly multiplier |
|---|---|---|
| `A` | numerical solver | 1.0 and 0.76 |
| `B` | 1 FNO | 1.0 and 0.76 |
| `C` | 1 FNO | one factor chosen on validation, evaluated once on test |
| `D` | K FNOs, N/K members each | same as A and B |

- A multiplier **below 1 is deflation**. Never label it "no inflation" or "inflation".
- Exclude spin-up using a window fixed in advance, and also show per-cycle curves.
- Include climatology, the time-matched training mean, persistence and no-sensor runs.
- Use several start times and sensor masks. Make no claim from a single run.

The legacy runs did none of this: A, B and D used 0.76, C used 1.0, and runs were unpaired.

---

## 4. Metric definitions (get these exactly right)

- **Spread-skill ratio.** For a calibrated ensemble, `RMSE(ens_mean)^2 ~= ((N+1)/N) * mean_variance`.
  Report `ratio = sqrt(((N+1)/N) * mean_var) / rmse_of_mean`. **Ratio < 1 means overconfident.**
  Report it per cycle and over a window that excludes
  spin-up; one pooled number can hide a collapsed ensemble.
- **CRPS**, fair/unbiased ensemble form:
  `CRPS = mean_i|x_i - y| - (1/(2*N*(N-1))) * sum_ij |x_i - x_j|`
  (note `N*(N-1)`, not `N^2` — the biased version will quietly flatter small ensembles).
- **Rank histogram.** Rank of truth among sorted members, per grid cell, accumulated.
  U-shaped is consistent with too little spread, but bias can also cause it. Report both
  tails, their sum and their difference. Equal tails do not prove zero bias.
- **Cost.** Wall-clock seconds AND estimated USD per assimilation cycle, as the median of
  repeated timings. State the hardware and the assumed hourly price.

---

## 5. Stack and hard conventions

- **JAX everywhere.** `jax` + `jax-cfd` + `equinox`. Do **not** introduce PyTorch. Do not
  mix frameworks. The EnKF must be `jit`-compilable end to end.
- **Ensemble is a batch dimension.** Never loop over members in Python. Shape convention is
  `(N_ens, H, W)` throughout, always ensemble-first.
- **Explicit PRNG keys.** No global RNG. Thread `jax.random.PRNGKey` through; every function
  that samples takes a `key` argument.
- **float32** by default; `float64` only inside the residual computation (enable
  `jax_enable_x64` locally there if needed for conditioning).
- **Hydra** for all config. No magic numbers in source. If you're about to hardcode a
  physical constant, it belongs in `configs/`.
- **Type hints everywhere.** `jaxtyping` annotations on array shapes where non-obvious.
- **Docstrings state the physics**, not just the signature. Say what the tensor *means*.
- Save every reported number as JSON with its config, seed and git SHA. W&B logging exists
  in training but is off by default.

### Non-negotiable invariants

1. `H` (observation operator) is **exact and analytic** — sparse point sampling. It is
   **never learned**. Only the forward model `M` is replaced by a network.
2. The residual check uses the **true discretised PDE operator**, never the surrogate.
   The residual must never depend on network weights.
3. `A_numerical` is the reference run and must stay runnable at all times. Check that it is
   itself calibrated before using it as a control.
4. Never report accuracy without calibration alongside. RMSE alone hides the entire point
   of this project.

---

## 6. Layout

```
src/noda/
  physics/      solver.py (jax-cfd wrapper) | residual.py (PDE residual check)
                observation.py (H, exact, sparse point sampling)
  data/         generate.py (trajectories, incl. held-out OOD regime) | sensors.py (masks)
  models/       fno.py (Equinox FNO, learns the dt flow map) | train.py (rollout-regularised)
  assimilation/ enkf.py (THE CORE) | inflation.py | ood.py (residual trigger + fallback)
  eval/         metrics.py (spread-skill, CRPS, rank hist) | divergence.py | benchmark.py | calibration.py | ood.py
  utils/        seed.py, io.py
configs/        hydra: data/ model/ da/ experiment/
tests/          physics conservation, EnKF known-answer, metric correctness
```

**`assimilation/enkf.py` is the heart of the repo.** Two forward operators behind one
interface: `numerical` (jax-cfd, gold standard) and `surrogate` (FNO). They must be swappable
by config alone, with nothing else changing. That swappability *is* the experiment.

---

## 7. Physics reference

2D forced incompressible Navier-Stokes, vorticity form, periodic domain:

```
dw/dt + u . grad(w) = nu * lap(w) - alpha * w + f
w = curl(u),  div(u) = 0,  f = curl of sin(k*y) x_hat  (Kolmogorov forcing)
```

State is vorticity `w(x,y,t)` on a 128x128 periodic grid. Derivatives via FFT (domain is
periodic — use spectral, not finite differences). `nu = 1/Re`.

**Residual**, for consecutive fields:
```
R = (w_{t+1} - w_t)/dt + u.grad(w) - nu*lap(w) + alpha*w - f
```
Report `||R||` normalised by `||dw/dt||` so it is dimensionless. Whether one threshold
transfers across regimes has not been shown.

**OOD regime** for Experiment 4: hold out a shifted Reynolds number (and/or altered forcing
wavenumber) at data-generation time. Never let it touch training.

---

## 8. Original build order (historical)

This was the July 2026 plan. The current work follows the audit fixes.

Work in this order. Each day must end with its exit criterion met before moving on.

| Day | Work | Exit criterion |
|---|---|---|
| 1 | Scaffold, jax-cfd data-gen, `H`, sensor masks, OOD holdout | Trajectories on disk, reproducible from config |
| 2 | FNO + rollout-regularised training | Trained surrogate; divergence-horizon figure (**Exp 1**) |
| 3 | EnKF with both forward models, inflation, localization | RMSE drops vs. no-DA; known-answer test passes |
| 4 | Cost/latency benchmark + ensemble scaling | **Exp 2** table complete |
| 5 | Spread-skill, rank hist, multi-surrogate (conformal was planned, not built) | **Exp 3 — the core result** |
| 6 | Residual trigger, fallback, OOD demo; CI; Docker | **Exp 4** + green CI |
| 7 | Full sweep, figures, README, report | `make bench` regenerates everything |

**Scope discipline:** streaming service, Terraform, and dashboard are *stretch*. They are
never allowed to consume time budgeted for Experiments 2-3. If Day 6 slips, drop the
dashboard, not the science.

---

## 9. Pitfalls specific to this project

- **Ensemble collapse.** Members converge, spread -> 0, filter stops listening to
  observations and diverges. Symptom: spread-skill crashes and RMSE climbs together.
  Fix: inflation + localization. Add a regression test that fails if spread collapses
  below a floor.
- **Localization radius is not optional** at N=100 in 16,384 dimensions. Without it you get
  spurious long-range correlations from sampling noise. Tune it on the numerical control
  first, then reuse.
- **Do not evaluate the surrogate only one-step.** One-step loss looks great while rollout
  is unstable. Early-stop on **rollout stability**, not one-step MSE.
- **Tune inflation on validation data only.** Report matched factors for every model, and
  tuned factors separately. Never tune on the evaluation trajectory.
- **Check that the flow is turbulent** in the evaluation window before calling it so.
- **Do not let the OOD data leak into training.** Check this explicitly; it silently
  destroys Experiment 4.
- **Beware the biased CRPS estimator.** Using `N^2` instead of `N*(N-1)` makes small
  ensembles look better than they are — which would corrupt the ensemble-size scaling curve.

---

## 10. Honesty rules for all writing in this repo

The individual components are published work (surrogate-accelerated EnKF; conformal UQ for
operator surrogates; physics-residual trust signals). **Never claim to have invented them.**

The aim is a controlled measurement of how shared surrogate error affects EnKF calibration.
The closest precedent is Kotsuki et al. (2025), who cycled an EnKF with ClimaX. State
negative results plainly and keep them in. Do not describe a hypothesis as a finding.

Related framing worth keeping accurate: ECMWF runs an ML forecast model operationally
(AIFS), but it still relies on physics-based data assimilation for initial conditions. The
forecast half is learned; the assimilation half is not. That is the gap this repo occupies
at small scale. Do not overstate it — at ECMWF scale the reasons also include observation
operators for raw radiances, decades of validated QC, and institutional risk tolerance, not
just compute.

---

## 11. Glossary (use these terms precisely)

- **Member** — one of N complete guesses of the *entire* field. There is **one filter** with
  N members. Members do not "vote"; they are full state vectors. (Common slip: calling
  members "filters".)
- **Spread** — std deviation across members. The uncertainty instrument.
- **Analysis** — the corrected state after assimilating observations.
- **Forecast** — the state after advancing forward, before correction.
- **Innovation** — `y_obs - H(x_forecast)`, i.e. observation minus prediction.
- **Inflation** — artificially widening spread to counter underdispersion.
- **Localization** — suppressing correlations beyond a radius to kill sampling noise.
- **Type A error** — uncertainty about the state. Spread is meant to represent it.
- **Type B error** — error in the model itself. The part shared by all members does not
  appear in spread. **This project's subject.**
