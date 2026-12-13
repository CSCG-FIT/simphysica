"""A captured coupled SPH substep must replay exactly what the eager path does.

Warp's hash grid build does not replay correctly inside a CUDA graph (water
samples went non-finite on the second replay), so the coupled solvers rebuild
it in ``prepare_substep`` before each replay. With one IISPH substep per rigid
substep and a fixed iteration count, the captured and eager paths perform the
same launches on the same grid, so their trajectories must agree.
"""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def _water_on_plate_model(device):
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
    model = builder.finalize(device=device)
    model.soft_contact_ke = 10000.0
    model.soft_contact_kd = 10.0
    return model, soft_count, len(points)


def _run(device, *, graph, steps):
    model, soft_count, water_count = _water_on_plate_model(device)
    physics = PhysicsConfig(
        solver="rigid_xpbd_sph",
        sph_particle_start=soft_count,
        sph_particle_count=water_count,
        sph_method="iisph",
        sph_dt=0.0005,
        sph_fixed_iterations=4,
        dt=0.0005,
        substeps=1,
        iterations=30,
        contact_forces=True,
        broad_phase="sap",
        rigid_contact_max=512,
        nconmax=128,
        njmax=512,
        use_cuda_graph=graph,
        cuda_graph_host_callbacks=graph,
        cuda_graph_capture_on_init=False,
    )
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(physics=physics, diagnostics_interval=1),
        )
    ) as simulation:
        if graph:
            simulation.capture_cuda_graph()
        assert simulation.cuda_graph_enabled == graph
        for _ in range(steps):
            simulation.step(1)
        positions = simulation.get_particle_state().position[0].copy()
        diagnostics = simulation.get_fluid_diagnostics()
    return positions[soft_count:], diagnostics


def test_captured_iisph_substep_matches_eager_stepping():
    if not wp.is_cuda_available():
        pytest.skip("CUDA is required by the rigid and SPH solvers")
    device = "cuda:3" if wp.get_cuda_device_count() > 3 else "cuda:0"
    eager, _ = _run(device, graph=False, steps=120)
    captured, diagnostics = _run(device, graph=True, steps=120)
    assert np.isfinite(captured).all()
    assert diagnostics["pressure_model"] == "iisph"
    assert diagnostics["pressure_iterations"] == 4
    assert diagnostics["density_error"] is None
    # Same launches on the same spatial hash: float32 round-off only.
    np.testing.assert_allclose(captured, eager, atol=1e-5, rtol=0)
    # And the water is still resting on the plate, not blown away.
    assert captured[:, 2].min() > 0.009
