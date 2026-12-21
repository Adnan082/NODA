import math

import pytest

from noda.eval.benchmark import run_experiment2


def test_run_experiment2_smoke(tiny_cfg, tmp_path):
    """Confirms the benchmark runs end-to-end (both forward models, cost sweep +
    accuracy comparison) and returns sane numbers, on tiny settings for speed --
    this is a reporting script over already-unit-tested primitives (Day 3's
    enkf_step/run_da), not new core math, so a lighter smoke test is appropriate
    here versus Day 3's exact known-answer tests.
    """
    cfg = tiny_cfg
    results = run_experiment2(
        cfg, n_ens_sweep=[2, 4], accuracy_n_cycles=2, accuracy_n_ens=4, out_dir=tmp_path
    )

    assert len(results["cost"]) == 4  # 2 forward models x 2 n_ens values
    for r in results["cost"]:
        assert r["seconds_per_cycle"] > 0
        assert r["usd_per_cycle"] > 0

    assert set(results["accuracy"].keys()) == {"numerical", "surrogate"}
    for rmse in results["accuracy"].values():
        assert math.isfinite(rmse) and rmse > 0

    assert (tmp_path / "experiment2_table.txt").exists()
    assert (tmp_path / "experiment2_cost.png").exists()


def test_short_trajectory_is_rejected(tiny_cfg, tmp_path):
    """B5: asking for more cycles than there are frames must raise, not clamp."""
    with pytest.raises(ValueError, match="frames"):
        run_experiment2(tiny_cfg, n_ens_sweep=[2], accuracy_n_cycles=40, accuracy_n_ens=2, out_dir=tmp_path)
