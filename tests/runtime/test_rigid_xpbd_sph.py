"""Rigid bodies, XPBD deformables and WCSPH water in one Newton state."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def test_combined_configuration_requires_a_water_range_and_host_hooked_graph():
    with pytest.raises(ValueError, match="particle range"):
        PhysicsConfig(solver="rigid_xpbd_sph")
    # The SPH spatial hash is rebuilt on the host before each replay, so a
    # standalone graph (no live hooks) cannot contain the water.
    with pytest.raises(ValueError, match="host_callbacks"):
        PhysicsConfig(
            solver="rigid_xpbd_sph",
            sph_particle_start=0,
            sph_particle_count=1,
            use_cuda_graph=True,
        )
    # IISPH's tolerance loop reads the density error on the host; a captured
    # substep needs a fixed iteration count.
    with pytest.raises(ValueError, match="fixed_iterations"):
        PhysicsConfig(
            solver="rigid_xpbd_sph",
            sph_particle_start=0,
            sph_particle_count=1,
            use_cuda_graph=True,
            cuda_graph_host_callbacks=True,
            sph_method="iisph",
        )
    captured = PhysicsConfig(
        solver="rigid_xpbd_sph",
        sph_particle_start=0,
        sph_particle_count=1,
        use_cuda_graph=True,
        cuda_graph_host_callbacks=True,
        sph_method="iisph",
        sph_fixed_iterations=4,
    )
    assert captured.sph_fixed_iterations == 4


def test_cuda_water_loads_a_plate_while_the_soft_block_is_untouched():
    if not wp.is_cuda_available():
        pytest.skip("CUDA is required by the rigid solver and WCSPH")
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6)
    # A static box floor (top face at z = 0): local particle/shape contacts
    # cover boxes, not planes.
    builder.add_shape_box(
        -1,
        xform=wp.transform([0, 0, -0.05], wp.quat_identity()),
        hx=1.0,
        hy=1.0,
        hz=0.05,
        cfg=cfg,
    )
    plate = builder.add_body(
        xform=wp.transform([0.1, 0, 0.005], wp.quat_identity()),
        mass=0.2,
        inertia=np.diag([0.0003] * 3),
        lock_inertia=True,
        label="plate",
    )
    builder.add_shape_box(body=plate, hx=0.06, hy=0.06, hz=0.005, cfg=cfg)
    builder.add_soft_grid(
        pos=wp.vec3(-0.12, -0.01, 0.004),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.01,
        cell_y=0.01,
        cell_z=0.01,
        density=100,
        k_mu=1000,
        k_lambda=2000,
        k_damp=0.01,
        particle_radius=0.003,
    )
    soft_count = builder.particle_count
    spacing = 0.004
    grid = np.arange(-0.016, 0.016 + 1e-9, spacing)
    points = np.stack(
        np.meshgrid(grid + 0.1, grid, np.arange(5) * spacing + 0.013, indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    volume = spacing**3
    builder.add_particles(
        pos=points.tolist(),
        vel=np.zeros_like(points).tolist(),
        mass=[volume * 998.0] * len(points),
        radius=[volume ** (1 / 3) / 2] * len(points),
    )
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke = 10000.0
    model.soft_contact_kd = 10.0
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid_xpbd_sph",
                    sph_particle_start=soft_count,
                    sph_particle_count=len(points),
                    dt=0.0005,
                    iterations=30,
                    contact_forces=True,
                    broad_phase="sap",
                    rigid_contact_max=512,
                    nconmax=128,
                    njmax=512,
                ),
                diagnostics_interval=1,
            ),
        )
    ) as simulation:
        soft_rest = simulation.get_particle_state().position[0, :soft_count].copy()
        loads = []
        for step in range(400):
            simulation.step(1)
            if step >= 300:
                loads.append(simulation.get_coupling_wrenches()[plate, 2])
        particles = simulation.get_particle_state().position[0]
        diagnostics = simulation.get_fluid_diagnostics()
    water = particles[soft_count:]
    assert np.isfinite(particles).all()
    # Water rests on the plate (top z=0.01) and never falls through it.
    assert water[:, 2].min() > 0.009
    assert diagnostics["sample_count"] == len(points)
    assert 900 < diagnostics["density_kg_m3"]["median"] < 1100
    # WCSPH owns only its range: the separate XPBD block merely settles.
    assert np.abs(particles[:soft_count] - soft_rest).max() < 0.005
    weight = len(points) * volume * 998.0 * 9.81
    # The plate carries the water: mean reaction ~ its weight, pointing down.
    assert -1.6 * weight < np.mean(loads) < -0.5 * weight
