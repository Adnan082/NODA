# NODA

NODA asks whether ensemble spread tracks analysis error when one deterministic Fourier Neural Operator forecasts every member of an ensemble Kalman filter. In a 128 × 128 forced-vorticity experiment with 20 members and 200 noisy sensors, one 70-cycle run gave a pooled spread–skill ratio of 0.207 for the FNO and 0.998 for the numerical model. Both runs used a 0.76 anomaly multiplier, and both frequently placed the truth outside the ensemble range. A separate inflation sweep and a five-network ensemble left large terminal errors. These exploratory results motivate a test of how shared forecast errors, initialisation and repeated deflation each affect calibration.

NODA is an offline research benchmark. Its current results cover the spin-up of a forced
flow, not developed turbulence.

## Status: under revision

An audit in December 2026 found that the results below do not support the claims
originally made for them. They are kept as labelled legacy evidence while the code and
experiments are corrected. The audit material is in [`audit/`](audit/), and the original
figures and tables are in [`legacy/`](legacy/).

**Code fixes so far (December 2026).** Both bugs below, the off-by-one OOD labels and the
trigger calibration on scored data are now fixed in the code and covered by tests. The
networks have **not** been retrained and the experiments have **not** been rerun, so every
result on this page still comes from the old code.

Known issues with the results:

- **Training bug.** Complex gradients were not conjugated before the Adam update
  (`src/noda/models/train.py`), so the imaginary parts of the spectral weights were
  updated in the wrong direction. This affects every FNO checkpoint used below
  ([list](legacy/CHECKPOINTS.md)).
- **Residual bug.** The advection term in the PDE residual had the wrong sign
  (`src/noda/physics/solver.py`). The solver itself uses jax-cfd and was unaffected.
- **Laminar window.** In the evaluated cycles, about 100% of the vorticity variance is in
  the single forced mode. The flow breaks up only around frames 200–300.
- **Spin-up pooling.** The spread–skill ratios pool all 70 cycles, including the large
  starting spread. In cycles 36–70 the ratio is 0.000 for both A and B.
- **Unpaired runs.** The Experiment 3 configurations used different random initial ensembles and
  observation noise. Each result is one run, without uncertainty estimates.
- **Test-set selection.** Inflation factors and the five networks were chosen using test
  data.
- **Missing baselines.** At cycle 70, the training-set mean at the same frame has an RMSE
  of 0.071, lower than the numerical filter's 0.116. The numerical model run without any
  sensors also ends at 0.116.

See [PROBLEM.md](PROBLEM.md) for the hypotheses and their current outcomes, and
[CLAUDE.md](CLAUDE.md) for architecture and conventions.

## Setup of the reported experiments

| Setting | Value |
|---|---|
| State | vorticity on a 128 × 128 periodic grid |
| Ensemble size | N = 20 members (the cost sweep also uses 10, 50 and 100) |
| Sensors | 200 fixed random grid points (about 1.2% of cells) |
| Observation noise | standard deviation 0.1 |
| Length | 70 assimilation cycles (Experiment 4 adds a 30-cycle burn-in) |
| Localisation | Gaspari–Cohn taper, zero beyond a radius of 4 grid cells |
| Initial ensemble | true initial state plus white noise (standard deviation 1.0) |
| Filter | stochastic EnKF with perturbed observations |

At this localisation radius, 55% of grid cells receive no direct sensor update.

## Quickstart

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

make data   # generate train/val/test/OOD trajectories + sensor mask
make test   # run the test suite
```

Training a surrogate and running the full experiment sweep need trained checkpoints,
which are not committed. See [infra/aws/README.md](infra/aws/README.md) for the training
workflow. Experiment 3 needs seeds 0, 1, 2, 3 and 7.

```bash
PYTHONPATH=src python -m noda.models.train   # trains one surrogate seed
make bench                                    # runs all four experiments, writes to figures/
```

## Docker

```bash
docker build --build-arg GIT_SHA=$(git rev-parse HEAD) -t noda .
docker run -it noda bash
```

The image is CPU-only and runs the test suite at build time.

## Legacy results

All figures and numbers in this section come from the pre-fix code. **Do not cite them as
current results.** Provenance is in [`legacy/README.md`](legacy/README.md).

### 1 -- Free-running surrogate

`python -m noda.eval.divergence`

<img src="legacy/assets/divergence_seed0.png" width="600">

Run without corrections, the surrogate becomes unstable, and its enstrophy grows far
beyond the true value. The true flow is still dominated by its forced mode over most of
this period, so this shows instability of the network rather than chaotic divergence.

An earlier version of this README said the EnKF-corrected surrogate stays on the
attractor. No assimilated curve is shown here, so that claim is withdrawn. In the audit's
runs, the surrogate ended cycle 70 at RMSE 1.016 with sensors and 1.034 without.

### 2 -- Cost and accuracy

`python -m noda.eval.benchmark`

<img src="legacy/assets/experiment2_cost.png" width="600">

The surrogate was 1.2–1.7× faster per cycle on CPU, based on one timing per point. After
70 cycles its RMSE was 0.999, against 0.083 for the numerical solver: about 12× worse in
this run. The speed-up did not buy accuracy.

### 3 -- Calibration

`python -m noda.eval.calibration`

<img src="legacy/assets/experiment3_summary_bars.png" width="800">

| Config | Forward model | Anomaly multiplier | Pooled spread–skill | RMSE at cycle 70 |
|---|---|---|---|---|
| A | numerical solver | 0.76 | 0.998 | 0.116 |
| B | 1 FNO (seed 0) | 0.76 | 0.207 | 1.016 |
| C | 1 FNO (seed 0) | 1.0, selected by sweep | 1.251 | 1.005 |
| D | 5 FNOs | 0.76 | 0.180 | 1.437 |

A ratio of 1 means spread matches error on average; below 1 means spread is too small. The
figure's labels are historical: a multiplier of 0.76 is deflation, so B is not "no
inflation", and C is not inflated.

- **A and B:** both ensembles collapsed under 0.76 deflation. Their pooled spreads are
  almost equal (0.131 and 0.139), so the lower ratio for B mostly reflects its larger
  error. A's 0.998 comes from pooling the starting spread with later errors and is not
  evidence of calibration.
- **C:** the selected factor was 1.0, which leaves the ensemble unchanged. Inflation above
  1 destabilised the filter: in the audit's runs, factors of 1.05 and 1.10 ended at RMSE
  1.99 and 10.5. This experiment therefore does not test whether inflation can correct
  surrogate error.
- **D:** terminal RMSE was 41% higher than B's. The networks were selected on the test
  set, and the cause is unresolved. The audit found weak individual networks and
  correlated errors between them; deflation also reduces the spread between networks.

<img src="legacy/assets/experiment3_rank_histograms.png" width="800">

A calibrated 20-member ensemble would place the truth below all members about 4.8% of the
time and above all members about 4.8% of the time.

| Config | Truth below all members | Truth above all members |
|---|---|---|
| A | ~43% | ~43% |
| B | ~35% | ~54% |
| C | ~2% | ~4% |
| D | ~31% | ~51% |

These values were **read from the figure**, not saved by the code. A, B and D place the
truth outside the ensemble far too often. The tails are nearly equal for A and unequal for
B, C and D. Equal tails do not show that A is unbiased, because errors of opposite sign in
different places or cycles can cancel. The unequal tails suggest a systematic error but do
not identify its source.

### 4 -- Out-of-distribution check

`python -m noda.eval.ood`

<img src="legacy/assets/experiment4_residual_and_rmse.png" width="600">
<img src="legacy/assets/experiment4_roc.png" width="450">

At cycle 35 the observations switch abruptly to an unrelated trajectory with a different
Reynolds number and forcing. The residual separates this one splice with an AUC of 0.971,
which is exactly 34 of 35 cycles; the missed cycle was labelled one step early.

- **Not specific to the regime:** in the audit, splices to an unrelated part of another
  trajectory from the *same* regime gave the same AUC.
- **A simpler signal did as well:** plain observation-minus-forecast error scored 1.0.
- **The fallback did not recover accuracy:** post-switch RMSE was 10.19 with it and 10.16
  without. In the audit it also failed with the correct OOD solver.

Detecting a regime change therefore remains open.

## Related work

Verified references (bibliographic record or abstract checked, December 2026):

- Burgers, van Leeuwen & Evensen (1998). [Analysis Scheme in the Ensemble Kalman Filter](https://www.knmi.nl/research/publications/analysis-scheme-in-the-ensemble-kalman-filter). *Mon. Wea. Rev.* 126, 1719–1724. The perturbed-observation filter used here.
- Gaspari & Cohn (1999). Construction of correlation functions in two and three dimensions. *Q. J. R. Meteorol. Soc.* 125, 723–757. The localisation taper used here.
- Hamill (2001). Interpretation of Rank Histograms for Verifying Ensemble Forecasts. *Mon. Wea. Rev.* 129, 550–560. Why histogram shape alone does not diagnose the cause.
- Gneiting, Raftery, Westveld & Goldman (2005). [Calibrated Probabilistic Forecasting Using Ensemble Model Output Statistics and Minimum CRPS Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/gneiting2005.pdf). *Mon. Wea. Rev.* 133.
- Anderson (2007). An adaptive covariance inflation error correction algorithm for ensemble filters. *Tellus A* 59, 210–224.
- Whitaker & Hamill (2012). Evaluating Methods to Account for System Errors in Ensemble Data Assimilation. *Mon. Wea. Rev.* 140, 3078–3089.
- Ferro (2014). [Fair scores for ensemble forecasts](https://ore.exeter.ac.uk/repository/handle/10871/20641). *Q. J. R. Meteorol. Soc.* The basis for the fair CRPS.
- Brajard, Carrassi, Bocquet & Bertino (2020). [Combining data assimilation and machine learning to emulate a dynamical model from sparse and noisy observations: a case study with the Lorenz 96 model](https://arxiv.org/abs/2001.01520). *J. Comput. Sci.* 44, 101171.
- Farchi, Laloyaux, Bonavita & Bocquet (2021). [Using machine learning to correct model error in data assimilation and forecast applications](https://arxiv.org/abs/2010.12605). *Q. J. R. Meteorol. Soc.*, [doi:10.1002/qj.4116](https://doi.org/10.1002/qj.4116).
- Kotsuki, Shiraishi & Okazaki (2025). [Ensemble data assimilation to diagnose AI-based weather prediction models: a case with ClimaX version 0.3.1](https://gmd.copernicus.org/articles/18/7215/2025/). *Geosci. Model Dev.* 18, 7215–7225. The closest precedent: an ensemble Kalman filter cycled with ClimaX, which showed weaker error growth than dynamical models and needed higher inflation.

## Layout

```
src/noda/
  physics/      solver.py (jax-cfd wrapper) | residual.py (PDE residual check)
                observation.py (H, exact, sparse point sampling)
  data/         generate.py (trajectories, incl. held-out OOD regime) | sensors.py
  models/       fno.py (Equinox FNO) | train.py (rollout-regularised training)
  assimilation/ enkf.py (the EnKF) | inflation.py | ood.py (fallback mechanism)
  eval/         metrics.py | divergence.py | benchmark.py | calibration.py | ood.py
  utils/        seed.py, io.py, sharding.py
configs/        hydra: physics/ data/ model/ da/ train/
infra/aws/      GPU training infrastructure (provision/bootstrap/terminate scripts)
tests/          solver stability, EnKF known-answer, metric correctness, and more
audit/          December 2026 audit scripts and report
legacy/         pre-fix figures and result tables
```
