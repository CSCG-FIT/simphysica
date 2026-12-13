"""Build the coupled fluid solver (WCSPH, IISPH or DFSPH) from a runtime config."""

from __future__ import annotations

import warnings

import numpy as np

from .sph_dfsph import DFSPHParams, DFSPHSolver
from .sph_iisph import IISPHParams, IISPHSolver
from .sph_warp import WCSPHParams, WCSPHSolver

FluidSolver = WCSPHSolver | IISPHSolver | DFSPHSolver


def build_fluid_solver(config, positions: np.ndarray, sample_mass: float, device):
    """One equal-mass water sample set, sized so that mass / rho0 is its volume.

    ``config.sph_method`` selects the pressure model; the material, viscosity,
    surface tension (none) and the wrapping domain are shared. The cube domain
    is a last resort only: vessel and table contacts come from the coupler.
    """
    if sample_mass <= 0.0:
        raise ValueError("water sample mass must be positive")
    volume = float(sample_mass) / config.sph_density
    particle_size = (volume / 0.8) ** (1 / 3)
    common = dict(
        particle_size=particle_size,
        rho0=config.sph_density,
        mu=config.sph_viscosity,
        gamma=0.0,
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
        # Speed cap of half a sample size per fluid step (3 m/s at 3 mm and
        # 0.5 ms, 30 m/s at WCSPH's 0.05 ms): a sample can then never jump
        # through a zero-thickness vessel wall, and the coupler's impulse
        # limiter (active whenever a cap is set) turns a penalty overshoot
        # into a one-step depenetration. Pouring speeds stay below 1.5 m/s.
        max_velocity=0.5 * particle_size / config.sph_dt,
    )
    if config.sph_method == "dfsph":
        params = DFSPHParams(
            **common,
            density_iterations=config.sph_density_iterations,
            divergence_iterations=config.sph_divergence_iterations,
        )
        return DFSPHSolver(positions, params, device=device)
    if config.sph_method == "iisph":
        params = IISPHParams(
            **common,
            max_iterations=config.sph_max_iterations,
            min_iterations=config.sph_min_iterations,
            density_tolerance=config.sph_density_tolerance,
            relaxation=config.sph_relaxation,
            fixed_iterations=config.sph_fixed_iterations,
            neighbor_cache=config.sph_neighbor_cache,
        )
        return IISPHSolver(positions, params, device=device)
    params = WCSPHParams(**common, stiffness=config.sph_stiffness)
    return WCSPHSolver(positions, params, device=device)


def fluid_contact_settings(fluid: FluidSolver, sample_count: int) -> dict:
    """Soft-contact margin and capacity of a fluid-only collision pipeline.

    A sample moves at most half a sample size per fluid step (the speed cap
    set by ``build_fluid_solver``), so a margin of one sample size still
    creates every wall contact, and every crossing candidate for
    ``SphRigidCoupler.resolve_crossings``, before the sample can reach the
    wall. Newton's default 10 mm margin made each sample in a teacup built
    from 251 convex parts produce ~17 contacts; the overflowing buffer then
    silently dropped the contacts of the highest-index samples, which fell
    through their vessel's wall.
    """
    return {
        "soft_contact_margin": float(fluid.params.particle_size),
        "soft_contact_max": max(16384, 16 * int(sample_count)),
    }


def fluid_diagnostics(fluid: FluidSolver, method: str, coupler=None) -> dict:
    density = fluid.rho.numpy()
    result = {"pressure_model": method, "sample_count": fluid.n}
    if coupler is not None:
        # Sample paths stopped at a zero-thickness vessel wall so far.
        result["shell_crossings_stopped"] = int(coupler.crossings.numpy()[0])
        peak = int(coupler.contact_peak.numpy()[0])
        capacity = int(coupler.contact_capacity)
        result["contacts"] = {"peak": peak, "capacity": capacity}
        if capacity and peak > capacity:
            warnings.warn(
                f"Fluid contact buffer overflowed ({peak} > {capacity}): "
                "wall contacts of the highest-index samples were dropped",
                RuntimeWarning,
                stacklevel=2,
            )
    if not np.any(density):
        result["density_kg_m3"] = None
        return result
    result["density_kg_m3"] = {
        "minimum": float(density.min()),
        "median": float(np.median(density)),
        "maximum": float(density.max()),
    }
    if isinstance(fluid, DFSPHSolver):
        result["density_iterations"] = fluid.params.density_iterations
        result["divergence_iterations"] = fluid.params.divergence_iterations
    if isinstance(fluid, IISPHSolver):
        result["pressure_iterations"] = int(fluid.last_iterations)
        error = float(fluid.last_density_error)
        # Not measured in the fixed-iteration (graph-captured) mode.
        result["density_error"] = None if np.isnan(error) else error
    return result
