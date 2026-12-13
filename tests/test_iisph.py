"""IISPH pressure solve: incompressibility, stability and the config contract."""

import numpy as np
import pytest


def _block(spacing, count, z0=0.0):
    axis = np.arange(count) * spacing
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    grid -= grid.mean(axis=0)
    grid[:, 2] += z0 - grid[:, 2].min() + spacing / 2
    return grid.astype(np.float32)


def _cuda_device():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA")
    return "cuda:3" if wp.get_cuda_device_count() > 3 else "cuda:0"


def test_iisph_params_reject_invalid_solve_controls():
    from simphysica.solvers.sph_iisph import IISPHParams

    with pytest.raises(ValueError):
        IISPHParams(max_iterations=0)
    with pytest.raises(ValueError):
        IISPHParams(min_iterations=5, max_iterations=2)
    with pytest.raises(ValueError):
        IISPHParams(density_tolerance=0.0)
    with pytest.raises(ValueError):
        IISPHParams(relaxation=1.5)


def test_runtime_config_validates_sph_method():
    from simphysica.runtime.config import PhysicsConfig

    config = PhysicsConfig(solver="rigid_sph", sph_method="iisph", sph_dt=0.0005)
    assert config.sph_method == "iisph"
    with pytest.raises(ValueError):
        PhysicsConfig(solver="rigid_sph", sph_method="invalid")
    with pytest.raises(ValueError):
        PhysicsConfig(solver="rigid_sph", sph_method="iisph", sph_max_iterations=0)
    with pytest.raises(ValueError):
        PhysicsConfig(solver="rigid_sph", sph_method="iisph", sph_relaxation=0.0)


def test_build_fluid_solver_selects_pressure_model():
    from simphysica.runtime.config import PhysicsConfig
    from simphysica.solvers.sph_fluid import build_fluid_solver
    from simphysica.solvers.sph_iisph import IISPHSolver
    from simphysica.solvers.sph_warp import WCSPHSolver

    positions = _block(0.01, 2)
    mass = 998.0 * 0.8 * 0.01**3
    wcsph = build_fluid_solver(
        PhysicsConfig(solver="rigid_sph"), positions, mass, "cpu"
    )
    iisph = build_fluid_solver(
        PhysicsConfig(solver="rigid_sph", sph_method="iisph"),
        positions,
        mass,
        "cpu",
    )
    assert isinstance(wcsph, WCSPHSolver) and isinstance(iisph, IISPHSolver)
    assert iisph.params.particle_size == pytest.approx(0.01)
    assert iisph.params.mass == pytest.approx(mass)


def test_iisph_compressed_block_relaxes_to_rest_density():
    """A block sampled 10 % too dense must be driven back near rest density."""
    device = _cuda_device()
    from simphysica.solvers.sph_iisph import IISPHParams, IISPHSolver

    size = 0.003
    params = IISPHParams(
        particle_size=size,
        rho0=998.0,
        mu=0.001,
        gamma=0.0,
        gravity=(0.0, 0.0, 0.0),
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
        density_tolerance=0.001,
        max_iterations=200,
    )
    # Sample spacing 0.8^(1/3) * size reproduces rest density; 3 % tighter is
    # ~10 % over-dense.
    spacing = (0.8 ** (1 / 3)) * size * 0.97
    solver = IISPHSolver(_block(spacing, 12), params, device=device)
    solver.compute_internal_forces()
    interior = solver.rho.numpy() > 1.05 * params.rho0
    assert interior.sum() > 100
    for _ in range(40):
        solver.substep(0.0005)
    solver.compute_internal_forces()
    density = solver.rho.numpy()
    assert np.isfinite(solver.positions_numpy()).all()
    assert density.max() < 1.02 * params.rho0
    assert solver.last_iterations >= params.min_iterations
    assert solver.last_density_error < params.density_tolerance


def test_iisph_resting_column_is_stable_at_large_steps():
    """Water settling under gravity at 0.5 ms steps stays put and incompressible.

    WCSPH at the same sample spacing needs 0.05 ms; the implicit pressure
    solve must not blow up, leak samples upward or compress the column.
    """
    device = _cuda_device()
    from simphysica.solvers.sph_iisph import IISPHParams, IISPHSolver

    size = 0.003
    spacing = (0.8 ** (1 / 3)) * size
    # The cube domain doubles as the glass: side walls half a spacing outside
    # the 10 x 10 column, so the water cannot spread into a puddle.
    wall = 5.0 * spacing
    params = IISPHParams(
        particle_size=size,
        rho0=998.0,
        mu=0.001,
        gamma=0.0,
        lower_bound=(-wall, -wall, 0.0),
        upper_bound=(wall, wall, 1.0),
        density_tolerance=0.001,
        max_iterations=200,
    )
    start = _block(spacing, 10, z0=0.0)
    solver = IISPHSolver(start, params, device=device)
    top0 = start[:, 2].max()
    for _ in range(400):  # 0.2 s
        solver.substep(0.0005)
    x = solver.positions_numpy()
    v = solver.velocities_numpy()
    assert np.isfinite(x).all() and np.isfinite(v).all()
    # No sample escapes upward or through the floor, the water has come to
    # rest, and the column has not collapsed: it settles from the cubic
    # lattice into a denser packing against the walls (the lattice starts
    # under-dense at its faces), but keeps most of its height.
    assert x[:, 2].max() < top0 + spacing
    assert x[:, 2].min() >= 0.0
    assert np.percentile(x[:, 2], 95) > 0.6 * top0
    assert np.abs(v).max() < 0.1
    solver.compute_internal_forces()
    density = solver.rho.numpy()
    assert density.max() < 1.02 * params.rho0
    # The interior (samples with a full neighbourhood) sits at rest density.
    interior = (
        np.all(np.abs(x[:, :2]) < wall - 2 * spacing, axis=1)
        & (x[:, 2] > 2 * spacing)
        & (x[:, 2] < x[:, 2].max() - 2 * spacing)
    )
    assert interior.sum() > 100
    assert abs(density[interior].mean() - params.rho0) < 0.02 * params.rho0
