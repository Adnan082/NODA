import os

# Force CPU: deterministic, reproducible test results. GPU float reductions are
# not guaranteed bit-associative, which would break the bit-identical
# reproducibility test.
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

# Force a non-interactive matplotlib backend: tests only ever savefig() to disk, but
# without this matplotlib may pick an interactive backend (e.g. TkAgg) that tries to
# open a real GUI window on first plt.subplots() call -- fails outright on a machine
# with no/broken Tk install, and is pointless overhead even where Tk does work.
import matplotlib

matplotlib.use("Agg")

import pathlib  # noqa: E402

import equinox as eqx  # noqa: E402
import pytest  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from noda.data.generate import run as generate_run  # noqa: E402
from noda.models.train import build_model  # noqa: E402
from noda.utils.seed import KeyPurpose, derive_key  # noqa: E402

CONFIG_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "configs")


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    """A complete miniature project in a temporary folder: 32x32 trajectories for every
    split, a sensor mask, and RANDOMLY initialised FNO checkpoints. Lets pipeline tests
    run on a clean clone or in Docker. Random weights exercise the plumbing only; no
    test using this fixture says anything about model quality.
    """
    root = tmp_path_factory.mktemp("tiny_project")
    overrides = [
        f"paths.output_dir={(root / 'data').as_posix()}",
        f"paths.model_dir={(root / 'checkpoints').as_posix()}",
        "physics.grid_size=32",
        "data.burn_in_steps=5",
        "data.substeps_per_save=2",
        "data.num_steps=25",
        "data.splits.train.num_trajectories=1",
        "data.splits.val.num_trajectories=1",
        "data.splits.test.num_trajectories=1",
        "data.splits.ood.num_trajectories=1",
        "data.splits.ood.overrides.data.burn_in_steps=5",
        "data.sensors.num_sensors=10",
        "model.width=4", "model.modes1=4", "model.modes2=4", "model.n_layers=1", "model.proj_channels=8",
    ]
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    generate_run(cfg)
    (root / "checkpoints").mkdir()
    for seed in (0, 1, 2, 3, 7):
        model = build_model(cfg, derive_key(seed, KeyPurpose.MODEL_INIT))
        eqx.tree_serialise_leaves(root / "checkpoints" / f"fno_seed{seed}_best.eqx", model)
    return cfg
