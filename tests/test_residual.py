"""Tests for the PDE residual referee (Day 6 / Experiment 4). The key property this
must have: small for a genuine solver trajectory, clearly larger for an unrelated
state pair -- otherwise it's useless as a trigger.
"""
import jax
import jax.numpy as jnp
from jax_cfd.spectral.utils import vorticity_to_velocity

from noda.physics.residual import pde_residual
from noda.physics.solver import (
    PhysicsConfig,
    advance,
    laplacian,
    make_equation,
    make_grid,
    make_step_fn,
    nonlinear_term,
    tendency_hat,
    velocity_hat,
    wavenumbers,
)

SMALL_CFG = PhysicsConfig(
    grid_size=32,
    domain_size=2 * jnp.pi,
    reynolds_number=1000.0,
    forcing_wavenumber=4,
    linear_drag=0.1,
    dt=7e-4,
)


def _spun_up_state(key):
    step_hat = make_step_fn(SMALL_CFG)
    w0 = 0.1 * jax.random.normal(key, (SMALL_CFG.grid_size, SMALL_CFG.grid_size), dtype=jnp.float32)
    return advance(w0, step_hat, n_substeps=200), step_hat


def test_residual_is_small_for_a_genuine_one_substep_transition():
    w_spun, step_hat = _spun_up_state(jax.random.PRNGKey(0))
    w_next = advance(w_spun, step_hat, n_substeps=1)
    r = pde_residual(w_spun, w_next, SMALL_CFG)
    assert r < 0.2


def test_residual_stays_small_for_a_multi_substep_transition_with_matching_dt():
    """The solver satisfies its own equation regardless of how many internal
    substeps elapsed -- AS LONG AS the residual's dt matches the actual elapsed
    time. This is the exact pitfall found empirically while building this: using
    the wrong dt makes a genuine trajectory look nearly as residual-large as
    random noise (see the next test).
    """
    w_spun, step_hat = _spun_up_state(jax.random.PRNGKey(0))
    w_next = advance(w_spun, step_hat, n_substeps=10)
    r = pde_residual(w_spun, w_next, SMALL_CFG, dt=SMALL_CFG.dt * 10)
    assert r < 0.2


def test_residual_is_large_when_dt_does_not_match_elapsed_time():
    """The same multi-substep pair as above, but with the WRONG (unscaled) dt --
    confirms dt must be passed explicitly, not silently assumed to be cfg.dt.
    """
    w_spun, step_hat = _spun_up_state(jax.random.PRNGKey(0))
    w_next = advance(w_spun, step_hat, n_substeps=10)
    r_wrong_dt = pde_residual(w_spun, w_next, SMALL_CFG)  # defaults to cfg.dt, mismatched
    r_right_dt = pde_residual(w_spun, w_next, SMALL_CFG, dt=SMALL_CFG.dt * 10)
    assert r_wrong_dt > r_right_dt


def test_residual_is_large_for_unrelated_random_states():
    w_spun, _ = _spun_up_state(jax.random.PRNGKey(0))
    w_random = 0.1 * jax.random.normal(jax.random.PRNGKey(1), w_spun.shape, dtype=jnp.float32)
    r = pde_residual(w_spun, w_random, SMALL_CFG)
    assert r > 0.5


def test_residual_clearly_separates_real_from_random():
    """The actual property the trigger depends on: a clear, wide gap between
    genuine-trajectory residuals and random-state residuals, not just two
    thresholds that happen to pass in isolation.
    """
    w_spun, step_hat = _spun_up_state(jax.random.PRNGKey(0))
    w_next_real = advance(w_spun, step_hat, n_substeps=1)
    w_random = 0.1 * jax.random.normal(jax.random.PRNGKey(1), w_spun.shape, dtype=jnp.float32)

    r_real = pde_residual(w_spun, w_next_real, SMALL_CFG)
    r_random = pde_residual(w_spun, w_random, SMALL_CFG)
    assert r_real < 0.5 * r_random


def test_residual_never_touches_a_network():
    """CLAUDE.md's non-negotiable invariant #2: pde_residual's signature has no
    model/checkpoint parameter at all -- structurally impossible to depend on
    learned weights, not just "happens not to" this time.
    """
    import inspect

    params = set(inspect.signature(pde_residual).parameters)
    assert params == {"w_t", "w_next", "cfg", "dt"}


def _turbulent_state():
    """A vigorous multi-scale field: advection matters here, unlike in the weak
    spun-up state above, whose tiny amplitude hid a reversed advection term (B2).
    """
    n = SMALL_CFG.grid_size
    noise_hat = jnp.fft.rfft2(jax.random.normal(jax.random.PRNGKey(4), (n, n), dtype=jnp.float32))
    kx, ky, k2 = wavenumbers(SMALL_CFG)
    w = jnp.fft.irfft2(jnp.where((k2 > 0) & (k2 < 36), noise_hat, 0.0))
    return 10.0 * w / jnp.std(w)


def test_advection_matches_manufactured_solution():
    """B2: for w = cos(x) + cos(2y), u.grad(w) = -1.5 sin(x) sin(2y) exactly."""
    n = SMALL_CFG.grid_size
    x, y = jnp.meshgrid(*(2 * [2 * jnp.pi * jnp.arange(n) / n]), indexing="ij")
    w = jnp.cos(x) + jnp.cos(2 * y)
    advection = jnp.fft.irfft2(nonlinear_term(jnp.fft.rfft2(w), *wavenumbers(SMALL_CFG)))
    assert jnp.allclose(advection, -1.5 * jnp.sin(x) * jnp.sin(2 * y), atol=1e-4)


def test_velocity_matches_jax_cfd():
    """B2: the residual's velocity must equal the solver's, not its negative."""
    w_hat = jnp.fft.rfft2(_turbulent_state())
    ours = velocity_hat(w_hat, *wavenumbers(SMALL_CFG))
    reference = vorticity_to_velocity(make_grid(SMALL_CFG))(w_hat)
    for a, b in zip(ours, reference):
        assert jnp.allclose(jnp.fft.irfft2(a), jnp.fft.irfft2(b), atol=1e-4)


def test_residual_tendency_matches_solver_equation():
    """B2: the residual's right-hand side must equal the solver's own explicit plus
    implicit terms, including the 2/3 dealiasing filter, on a vigorous field.
    """
    w = _turbulent_state() + 0.7  # non-zero mean also exercises the DC mode
    w_hat = jnp.fft.rfft2(w)
    equation = make_equation(SMALL_CFG)
    reference = equation.explicit_terms(w_hat) + equation.implicit_terms(w_hat)
    ours = tendency_hat(w_hat, SMALL_CFG)
    error = jnp.linalg.norm(ours - reference) / jnp.linalg.norm(reference)
    assert error < 1e-4


def test_laplacian_leaves_the_mean_alone():
    """B2: diffusion cannot act on a constant field. The DC wavenumber is zero; a
    placeholder used to avoid 0/0 in the velocity inversion must not leak in here.
    """
    n = SMALL_CFG.grid_size
    _, _, k2 = wavenumbers(SMALL_CFG)
    assert jnp.allclose(jnp.fft.irfft2(laplacian(jnp.fft.rfft2(jnp.ones((n, n))), k2)), 0.0)


def test_residual_is_small_for_a_vigorous_genuine_transition():
    w = _turbulent_state()
    w_next = advance(w, make_step_fn(SMALL_CFG), n_substeps=1)
    assert pde_residual(w, w_next, SMALL_CFG) < 0.1
