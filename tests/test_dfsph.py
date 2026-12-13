"""DFSPH public contracts, incompressibility and captured-step consistency."""

import numpy as np
import pytest
import warp as wp

from simphysica.runtime.config import PhysicsConfig
from simphysica.solvers.sph_dfsph import DFSPHParams, DFSPHSolver
from simphysica.solvers.sph_fluid import build_fluid_solver


def test_positive_projection_counts():
    with pytest.raises(ValueError):
        DFSPHParams(density_iterations=0)
    with pytest.raises(ValueError):
        DFSPHParams(divergence_iterations=0)
    with pytest.raises(ValueError):
        PhysicsConfig(sph_density_iterations=0)


def test_factory_preserves_physical_mass():
    mass = 998.0 * 0.8 * 0.002**3
    fluid = build_fluid_solver(
        PhysicsConfig(solver="rigid_sph", sph_method="dfsph"),
        np.zeros((1, 3), dtype=np.float32),
        mass,
        "cpu",
    )
    assert isinstance(fluid, DFSPHSolver)
    assert fluid.params.mass == pytest.approx(mass)


def block():
    axis = np.arange(10) * (0.8 ** (1 / 3) * 0.002 * 0.97)
    positions = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    return (positions - positions.mean(axis=0)).astype(np.float32)


@pytest.mark.gpu
def test_compression_relaxes_and_uncapped_momentum_is_conserved():
    params = DFSPHParams(
        particle_size=0.002,
        rho0=998,
        mu=0,
        gamma=0,
        gravity=(0, 0, 0),
        lower_bound=(-1, -1, -1),
        upper_bound=(1, 1, 1),
    )
    fluid = DFSPHSolver(block(), params, device="cuda:0")
    fluid.compute_internal_forces()
    assert fluid.rho.numpy().max() > 1.05 * params.rho0
    for _ in range(40):
        fluid.substep(0.0005)
    fluid.compute_internal_forces()
    assert np.isfinite(fluid.positions_numpy()).all()
    assert fluid.rho.numpy().max() < 1.02 * params.rho0
    np.testing.assert_allclose(fluid.v.numpy().sum(axis=0) * params.mass, 0, atol=1e-8)


@pytest.mark.gpu
def test_graph_replay_matches_eager():
    params = DFSPHParams(particle_size=0.002, gamma=0, gravity=(0, 0, 0))
    positions = block()
    fluid = DFSPHSolver(positions, params, device="cuda:0")
    fluid.substep(0.0005)
    wp.synchronize()
    fluid.x.assign(positions)
    fluid.v.zero_()
    fluid.build_grid()
    with wp.ScopedCapture(device=fluid.device) as capture:
        fluid.compute_internal_forces(build_grid=False)
        fluid.integrate(0.0005)
    for _ in range(8):
        fluid.build_grid()
        wp.capture_launch(capture.graph)
    measured = fluid.x.numpy().copy()
    fluid.x.assign(positions)
    fluid.v.zero_()
    for _ in range(8):
        fluid.substep(0.0005)
    np.testing.assert_allclose(fluid.x.numpy(), measured, atol=1e-7, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("count,spacing", [(5, 0.0016), (7, 0.0008)])
def test_step_matches_dfsph_projection_equations(count, spacing):
    """Independent NumPy equations, including more than 128 neighbors.

    Float32 hash summation differs from NumPy float64; the velocity tolerance
    bounds those rounding differences across the six Jacobi projections.
    Particle identity remains the original input index in both executions.
    """
    params = DFSPHParams(
        particle_size=0.002,
        mu=0,
        gamma=0,
        gravity=(0, 0, 0),
        lower_bound=(-1, -1, -1),
        upper_bound=(1, 1, 1),
    )
    axis = np.arange(count) * spacing
    positions = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    positions = positions.reshape(-1, 3).astype(np.float32)
    positions -= positions.mean(axis=0)
    velocity = -positions * 3
    dt = 0.0005
    h = params.support_radius
    delta = positions[:, None, :].astype(float) - positions[None, :, :]
    radius = np.linalg.norm(delta, axis=2)
    q = radius / h
    scale = 8 / (np.pi * h**3)
    kernel = scale * np.where(q <= 0.5, 6 * q**3 - 6 * q * q + 1, 2 * (1 - q) ** 3)
    kernel[q > 1] = 0
    gradient = np.zeros_like(delta)
    valid = (radius > 1e-5) & (q <= 1)
    derivative = scale * np.where(q <= 0.5, 6 * q * (3 * q - 2), -6 * (1 - q) ** 2)
    gradient[valid] = derivative[valid, None] * delta[valid] / (radius[valid, None] * h)
    gradient *= params.particle_volume
    density = params.particle_volume * kernel.sum(axis=1)
    denominator = (gradient**2).sum(axis=(1, 2)) + (gradient.sum(axis=1) ** 2).sum(
        axis=1
    )
    factor = np.divide(
        1, denominator, out=np.zeros_like(denominator), where=denominator > 1e-6
    )
    neighbors = ((radius > 0) & (radius < h)).sum(axis=1)
    if count == 7:
        assert neighbors.max() > 128
    expected = velocity.astype(float)
    for density_solve, iterations in ((False, 2), (True, 4)):
        for _ in range(iterations):
            rate = np.einsum(
                "ijk,ijk->i", expected[:, None, :] - expected[None, :, :], gradient
            )
            if density_solve:
                rate += (density - 1) / dt
            else:
                rate[neighbors < 20] = 0
            multiplier = -np.maximum(rate, 0) * factor
            symmetric = multiplier[:, None] + multiplier[None, :]
            symmetric[np.abs(symmetric) <= 1e-5 * (dt if density_solve else 1)] = 0
            expected += np.einsum("ij,ijk->ik", symmetric, gradient)
    fluid = DFSPHSolver(positions, params, device="cuda:0", velocities=velocity)
    fluid.substep(dt)
    np.testing.assert_allclose(fluid.v.numpy(), expected, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(
        fluid.positions_numpy(), positions + dt * expected, atol=2e-7, rtol=2e-4
    )


def test_external_force_and_gravity_are_applied_once():
    params = DFSPHParams(particle_size=0.002, gamma=0, mu=0)
    fluid = DFSPHSolver(np.array([[0, 0, 0.5]], dtype=np.float32), params, device="cpu")
    acceleration = np.array([0, 2, 0], dtype=np.float32)
    forces = wp.array([acceleration * params.mass], dtype=wp.vec3, device="cpu")
    fluid.compute_internal_forces()
    fluid.integrate(0.0005, external_forces=forces)
    expected = (np.array(params.gravity) + acceleration) * 0.0005
    np.testing.assert_allclose(fluid.v.numpy()[0], expected, atol=1e-9, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("rebuild_interval", [2, 4])
def test_reused_hash_matches_fresh_hash_for_moving_fluid(rebuild_interval):
    """Moving neighbors must remain complete when a rigid graph reuses its hash.

    The reference rebuilds every fluid step. Float32 summation order may change
    with a wider query, so compare density within 0.02 kg/m³ and poses within
    2e-7 m, the same rounding scale as the projection-equation contract.
    """
    axis = np.arange(10) * 0.00177
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    points = points.reshape(-1, 3).astype(np.float32)
    points -= points.mean(axis=0)
    velocities = np.tile([1.0, 0.37, 0.19], (len(points), 1)).astype(np.float32)
    params = DFSPHParams(
        particle_size=0.002,
        mu=0,
        gamma=0,
        gravity=(0, 0, 0),
        lower_bound=(-1, -1, -1),
        upper_bound=(1, 1, 1),
    )
    reused = DFSPHSolver(points, params, device="cuda:0", velocities=velocities)
    fresh = DFSPHSolver(points, params, device="cuda:0", velocities=velocities)
    for step in range(40):
        if step % rebuild_interval == 0:
            reused.build_grid()
        reused.compute_internal_forces(build_grid=False)
        fresh.compute_internal_forces()
        np.testing.assert_allclose(
            reused.rho.numpy(), fresh.rho.numpy(), atol=0.02, rtol=0
        )
        reused.integrate(0.0005)
        fresh.integrate(0.0005)
        np.testing.assert_allclose(
            reused.positions_numpy(), fresh.positions_numpy(), atol=2e-7, rtol=0
        )


@pytest.mark.gpu
def test_reused_hash_graph_matches_fresh_steps_with_neighbor_overflow():
    """A four-fluid-step graph must retain complete overflow queries too."""
    axis = np.arange(7) * 0.0008
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    points = points.reshape(-1, 3).astype(np.float32)
    points -= points.mean(axis=0)
    velocities = np.tile([1.0, 0.37, 0.19], (len(points), 1)).astype(np.float32)
    params = DFSPHParams(
        particle_size=0.002,
        mu=0,
        gamma=0,
        gravity=(0, 0, 0),
        lower_bound=(-1, -1, -1),
        upper_bound=(1, 1, 1),
        max_velocity=2.0,
    )
    reused = DFSPHSolver(points, params, device="cuda:0", velocities=velocities)
    fresh = DFSPHSolver(points, params, device="cuda:0", velocities=velocities)
    reused.compute_internal_forces()
    assert reused.counts.numpy().max() > 128
    with wp.ScopedCapture(device=reused.device) as capture:
        for _ in range(4):
            reused.compute_internal_forces(build_grid=False)
            reused.integrate(0.0005)
    for _ in range(8):
        reused.build_grid()
        wp.capture_launch(capture.graph)
        for _ in range(4):
            fresh.substep(0.0005)
    # Query traversal order changes only float32 accumulation, as in the
    # independent projection-equation and compact-grid contracts.
    np.testing.assert_allclose(
        reused.positions_numpy(), fresh.positions_numpy(), atol=2e-7, rtol=0
    )
    np.testing.assert_allclose(reused.rho.numpy(), fresh.rho.numpy(), atol=0.02, rtol=0)
