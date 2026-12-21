import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from noda.assimilation.enkf import (
    NumericalForwardModel,
    build_forward_model,
    make_ensemble_advance,
    physics_config_from_cfg,
)
from noda.assimilation.ood import FallbackForwardModel, ensemble_residual
from noda.eval import ood as ood_eval
from noda.eval.ood import run_experiment4
from noda.models.train import load_split


def _surrogate(cfg, n_ens):
    fm_cfg = cfg.copy()
    OmegaConf.set_struct(fm_cfg, False)
    fm_cfg.da.forward_model = OmegaConf.create({"name": "surrogate", "checkpoint": f"{cfg.paths.model_dir}/fno_seed0_best.eqx"})
    fm_cfg.da.n_ens = n_ens
    OmegaConf.set_struct(fm_cfg, True)
    return build_forward_model(fm_cfg)


def test_fallback_never_triggering_matches_pure_surrogate(tiny_cfg):
    """threshold=inf -> the residual can never exceed it -> FallbackForwardModel
    must behave IDENTICALLY to the surrogate alone. Same reasoning as Day 3's
    zero-spread known-answer tests: an extreme, exactly-predictable case first,
    before trusting the mid-range behavior.
    """
    cfg = tiny_cfg
    n_ens = 5
    physics_cfg = physics_config_from_cfg(cfg)
    cycle_dt = physics_cfg.dt * cfg.da.assimilation_interval_substeps
    surrogate = _surrogate(cfg, n_ens)
    numerical = NumericalForwardModel(ensemble_advance_fn=make_ensemble_advance(physics_cfg, cfg.da.assimilation_interval_substeps))

    truth = jnp.asarray(load_split(pathlib.Path(cfg.data.output_dir), "test")[0])[0]
    state = jnp.stack([truth] * n_ens)
    key = jax.random.PRNGKey(0)

    fallback = FallbackForwardModel(
        surrogate=surrogate, numerical=numerical, physics_cfg=physics_cfg, cycle_dt=cycle_dt, threshold=jnp.inf
    )
    assert jnp.allclose(fallback.advance(state, key), surrogate.advance(state, key))


def test_fallback_always_triggering_matches_pure_numerical(tiny_cfg):
    """threshold=-inf -> always fires -> must behave IDENTICALLY to the numerical
    solver alone.
    """
    cfg = tiny_cfg
    n_ens = 5
    physics_cfg = physics_config_from_cfg(cfg)
    cycle_dt = physics_cfg.dt * cfg.da.assimilation_interval_substeps
    surrogate = _surrogate(cfg, n_ens)
    numerical = NumericalForwardModel(ensemble_advance_fn=make_ensemble_advance(physics_cfg, cfg.da.assimilation_interval_substeps))

    truth = jnp.asarray(load_split(pathlib.Path(cfg.data.output_dir), "test")[0])[0]
    state = jnp.stack([truth] * n_ens)
    key = jax.random.PRNGKey(0)

    fallback = FallbackForwardModel(
        surrogate=surrogate, numerical=numerical, physics_cfg=physics_cfg, cycle_dt=cycle_dt, threshold=-jnp.inf
    )
    assert jnp.allclose(fallback.advance(state, key), numerical.advance(state, key))


def test_ensemble_residual_is_positive_and_finite(tiny_cfg):
    cfg = tiny_cfg
    n_ens = 5
    physics_cfg = physics_config_from_cfg(cfg)
    cycle_dt = physics_cfg.dt * cfg.da.assimilation_interval_substeps
    surrogate = _surrogate(cfg, n_ens)

    truth = jnp.asarray(load_split(pathlib.Path(cfg.data.output_dir), "test")[0])[0]
    state = jnp.stack([truth] * n_ens)
    key = jax.random.PRNGKey(0)
    forecast = surrogate.advance(state, key)

    r = ensemble_residual(state, forecast, physics_cfg, cycle_dt)
    assert jnp.isfinite(r)
    assert r > 0


def test_run_experiment4_smoke(tiny_cfg, tmp_path):
    """Confirms the full Experiment 4 pipeline (threshold calibration, spliced
    in-distribution/OOD sequence, naive vs. protected runs, ROC) executes end-to-end
    and returns sane shapes/values, on tiny settings for speed.
    """
    cfg = tiny_cfg
    n_cycles, n_ens, switch_cycle, burn_in_cycles = 6, 4, 3, 2

    results = run_experiment4(
        cfg, n_cycles=n_cycles, n_ens=n_ens, switch_cycle=switch_cycle, burn_in_cycles=burn_in_cycles, out_dir=tmp_path
    )

    assert results["naive_rmse"].shape == (n_cycles,)
    assert results["protected_rmse"].shape == (n_cycles,)
    assert results["naive_residuals"].shape == (n_cycles,)
    assert jnp.isfinite(results["naive_rmse"]).all()
    assert jnp.isfinite(results["protected_rmse"]).all()
    assert 0.0 <= results["roc_auc"] <= 1.0

    assert (tmp_path / "experiment4_table.txt").exists()
    assert (tmp_path / "experiment4_residual_and_rmse.png").exists()
    assert (tmp_path / "experiment4_roc.png").exists()


SMALL_RUN = {"n_cycles": 6, "n_ens": 4, "switch_cycle": 3, "burn_in_cycles": 2}


def _change_split(monkeypatch, split_to_change, first_changed_frame):
    """Make load_split return altered data for one split from a given frame onward."""
    original = ood_eval.load_split

    def patched(data_dir, split):
        data = np.array(original(data_dir, split))
        if split == split_to_change:
            data[:, first_changed_frame:] += np.random.default_rng(0).normal(size=data[:, first_changed_frame:].shape)
        return data

    monkeypatch.setattr(ood_eval, "load_split", patched)


def test_ood_label_starts_after_first_ood_observation_is_assimilated(tiny_cfg, tmp_path):
    """B3: the residual at cycle t is computed BEFORE cycle t's observation is used. The
    first OOD observation arrives at the switch cycle, so the first residual it can
    affect is one cycle later. Labelling the switch cycle positive was off by one.
    """
    switch = SMALL_RUN["switch_cycle"]
    results = run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
    assert not results["is_ood"][: switch + 1].any()
    assert results["is_ood"][switch + 1 :].all()


def test_trigger_calibration_ignores_the_evaluation_data(tiny_cfg, tmp_path, monkeypatch):
    """B4: changing the scored part of the TEST trajectory must not move the trigger."""
    before = run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
    _change_split(monkeypatch, "test", SMALL_RUN["burn_in_cycles"] + 1)
    after = run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
    assert (after["naive_residuals"] != before["naive_residuals"]).any()  # the change was seen
    assert after["ema_init"] == before["ema_init"]
    assert after["margin"] == before["margin"]


def test_no_look_ahead_at_ood_data(tiny_cfg, tmp_path, monkeypatch):
    """B4: residuals and decisions up to and including the switch cycle must not depend
    on the OOD trajectory; later residuals must.
    """
    switch = SMALL_RUN["switch_cycle"]
    before = run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
    _change_split(monkeypatch, "ood", 0)
    after = run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
    for name in ("naive_residuals", "naive_triggered", "protected_triggered"):
        assert np.array_equal(after[name][: switch + 1], before[name][: switch + 1])
    assert (after["naive_residuals"][switch + 1 :] != before["naive_residuals"][switch + 1 :]).all()


def test_prng_keys_are_not_reused_across_purposes(tiny_cfg, tmp_path, monkeypatch):
    """B8: observation noise and the filter's own perturbations must be independent. The
    same key was used for both during burn-in. Naive and protected runs deliberately
    share one filter key, so that they are a paired comparison.
    """
    obs_keys, run_keys = [], []
    obs_original, run_original = ood_eval._obs_from_truths, ood_eval._run_with_diagnostics

    def obs_spy(cfg, sensor_indices, truths, key):
        obs_keys.append(tuple(np.asarray(key)))
        return obs_original(cfg, sensor_indices, truths, key)

    def run_spy(*args, **kwargs):
        run_keys.append(tuple(np.asarray(kwargs["key"])))
        return run_original(*args, **kwargs)

    monkeypatch.setattr(ood_eval, "_obs_from_truths", obs_spy)
    monkeypatch.setattr(ood_eval, "_run_with_diagnostics", run_spy)
    run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)

    assert not set(obs_keys) & set(run_keys)
    assert len(set(obs_keys)) == len(obs_keys)
    assert run_keys[-2] == run_keys[-1]


@pytest.mark.parametrize("split", ["test", "ood"])
def test_short_trajectory_is_rejected(tiny_cfg, tmp_path, monkeypatch, split):
    """B5: JAX clamps out-of-range indices instead of raising, so a trajectory that is
    too short would silently repeat its last frame.
    """
    original = ood_eval.load_split
    monkeypatch.setattr(
        ood_eval, "load_split", lambda d, s: original(d, s)[:, :3] if s == split else original(d, s)
    )
    with pytest.raises(ValueError, match="frames"):
        run_experiment4(tiny_cfg, out_dir=tmp_path, **SMALL_RUN)
