"""Thin wrapper around jax_cfd's spectral 2D Navier-Stokes solver (vorticity form,
periodic domain, Kolmogorov forcing).

ALL jax_cfd-specific API calls are isolated inside this module -- nothing else in
NODA imports jax_cfd directly. If the installed jax-cfd version's API differs from
what's used here, only this file needs to change.

State convention: vorticity field w(x, y) as a real float32 array, shape (H, W).
Ensemble batching ((N, H, W)) happens one layer up via vmap, never inside this
module.

Physics: dw/dt + u.grad(w) = nu*lap(w) - alpha*w + f,
         f = curl(sin(k_f * y) x_hat)  (Kolmogorov forcing),  nu = 1 / reynolds_number.
"""
from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import jax_cfd.base.forcings as cfd_forcings
import jax_cfd.base.grids as cfd_grids
import jax_cfd.spectral.equations as spectral_equations
import jax_cfd.spectral.time_stepping as time_stepping
import jax_cfd.spectral.utils as spectral_utils
from jaxtyping import Array, Complex, Float


@dataclasses.dataclass(frozen=True)
class PhysicsConfig:
    grid_size: int
    domain_size: float
    reynolds_number: float
    forcing_wavenumber: int
    linear_drag: float
    dt: float
    smooth: bool = True


def make_grid(cfg: PhysicsConfig) -> cfd_grids.Grid:
    return cfd_grids.Grid(
        (cfg.grid_size, cfg.grid_size),
        domain=((0, cfg.domain_size), (0, cfg.domain_size)),
    )


def make_equation(cfg: PhysicsConfig) -> spectral_equations.NavierStokes2D:
    """The jax_cfd vorticity equation the solver integrates. Exposed so tests can check
    the residual's tendency against the solver's own right-hand side.
    """
    grid = make_grid(cfg)
    # forcing_fn must be Callable[[Grid], ForcingFn]: NavierStokes2D calls it with
    # the grid internally (see its __post_init__), so partially apply k here.
    forcing_fn = functools.partial(cfd_forcings.kolmogorov_forcing, k=cfg.forcing_wavenumber)
    return spectral_equations.NavierStokes2D(
        viscosity=1.0 / cfg.reynolds_number,
        grid=grid,
        smooth=cfg.smooth,
        forcing_fn=forcing_fn,
        drag=cfg.linear_drag,
    )


def make_step_fn(cfg: PhysicsConfig):
    """Return step_hat(vorticity_hat) -> vorticity_hat, advancing one internal
    dt in Fourier space.
    """
    return time_stepping.crank_nicolson_rk4(make_equation(cfg), cfg.dt)


def vorticity_to_hat(w: Float[Array, "H W"]) -> Complex[Array, "H W"]:
    return jnp.fft.rfft2(w)


def hat_to_vorticity(w_hat: Complex[Array, "H W"]) -> Float[Array, "H W"]:
    return jnp.fft.irfft2(w_hat).astype(jnp.float32)


def advance(w: Float[Array, "H W"], step_hat, n_substeps: int) -> Float[Array, "H W"]:
    """Advance one ensemble member by n_substeps internal steps (= one
    assimilation interval). Uses lax.scan, not a Python loop -- traceable and
    vmap-safe.
    """
    w_hat0 = vorticity_to_hat(w)
    w_hat_t, _ = jax.lax.scan(lambda wh, _: (step_hat(wh), None), w_hat0, xs=None, length=n_substeps)
    return hat_to_vorticity(w_hat_t)


def make_ensemble_advance(cfg: PhysicsConfig, n_substeps: int):
    """Return advance_ensemble: (N, H, W) -> (N, H, W). This is what
    assimilation.enkf.NumericalForwardModel wraps.
    """
    step_hat = make_step_fn(cfg)
    return jax.vmap(lambda w: advance(w, step_hat, n_substeps))


# --- shared spectral primitives, reused verbatim by physics/residual.py (Day 6) so
# the residual referee uses an IDENTICAL discretization to the solver's own RHS. ---


def wavenumbers(cfg: PhysicsConfig):
    """kx, ky, k2 arrays matching the grid's rfft2 layout -- the single source of
    truth for spectral derivatives, shared between the solver's RHS and the
    residual referee. k2 is exact, including k2 = 0 at the DC (mean) mode; code that
    divides by it must guard that mode itself (see velocity_hat).
    """
    n = cfg.grid_size
    k1d = 2.0 * jnp.pi * jnp.fft.fftfreq(n, d=cfg.domain_size / n)
    kx_full, ky_full = jnp.meshgrid(k1d, k1d, indexing="ij")
    kx = kx_full[:, : n // 2 + 1]
    ky = ky_full[:, : n // 2 + 1]
    return kx, ky, kx**2 + ky**2


def laplacian(w_hat: Complex[Array, "H Wh"], k2) -> Complex[Array, "H Wh"]:
    return -k2 * w_hat


def velocity_hat(w_hat: Complex[Array, "H Wh"], kx, ky, k2) -> tuple[Array, Array]:
    """Velocity (u, v) from vorticity, with w = dv/dx - du/dy. The streamfunction solves
    lap(psi) = -w, so psi_hat = +w_hat / k2, u = dpsi/dy and v = -dpsi/dx: the same
    convention as jax_cfd. The mean of w carries no velocity, so the DC mode is set by a
    placeholder divisor and then removed by the zero wavenumber.
    """
    psi_hat = w_hat / jnp.where(k2 == 0, 1.0, k2)
    return 1j * ky * psi_hat, -1j * kx * psi_hat


def nonlinear_term(w_hat: Complex[Array, "H Wh"], kx, ky, k2) -> Complex[Array, "H Wh"]:
    """u . grad(w), evaluated on the grid in the solver's own advective form. No
    dealiasing filter is applied here; tendency_hat adds it.
    """
    u_hat, v_hat = velocity_hat(w_hat, kx, ky, k2)
    u, v = jnp.fft.irfft2(u_hat), jnp.fft.irfft2(v_hat)
    w_x, w_y = jnp.fft.irfft2(1j * kx * w_hat), jnp.fft.irfft2(1j * ky * w_hat)
    return jnp.fft.rfft2(u * w_x + v * w_y)


def forcing_hat(cfg: PhysicsConfig) -> Complex[Array, "H Wh"]:
    """Kolmogorov forcing f = curl(sin(k_f*y) x_hat), in vorticity space -- the
    SAME forcing jax_cfd's NavierStokes2D applies internally (built the identical
    way: cfd_forcings.kolmogorov_forcing gives the physical-space forcing velocity
    field, which gets curled into vorticity space here), but exposed standalone so
    physics/residual.py can evaluate it without constructing a full solver/equation
    object. State-independent (Kolmogorov forcing is a fixed function of position),
    so this can be precomputed once and reused across residual evaluations.
    """
    grid = make_grid(cfg)
    forcing_fn = cfd_forcings.kolmogorov_forcing(grid, k=cfg.forcing_wavenumber)
    fx, fy = forcing_fn(None)  # kolmogorov_forcing ignores its argument
    fx_hat = jnp.fft.rfft2(fx.data)
    fy_hat = jnp.fft.rfft2(fy.data)
    kx, ky, _ = wavenumbers(cfg)
    return 1j * kx * fy_hat - 1j * ky * fx_hat


def tendency_hat(w_hat: Complex[Array, "H Wh"], cfg: PhysicsConfig) -> Complex[Array, "H Wh"]:
    """dw/dt in Fourier space: -u.grad(w) + nu*lap(w) - alpha*w + f, the same
    right-hand side the solver integrates (checked in tests/test_residual.py), including
    its 2/3-rule filter on the advection term when cfg.smooth is set.
    """
    kx, ky, k2 = wavenumbers(cfg)
    advection_hat = nonlinear_term(w_hat, kx, ky, k2)
    if cfg.smooth:
        advection_hat = advection_hat * spectral_utils.brick_wall_filter_2d(make_grid(cfg))
    return (
        -advection_hat
        + laplacian(w_hat, k2) / cfg.reynolds_number
        - cfg.linear_drag * w_hat
        + forcing_hat(cfg).astype(w_hat.dtype)
    )
