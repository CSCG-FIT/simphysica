"""Coupled rigid/FEM contact forces stay physical and globally indexed."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def test_coupled_native_rigid_contact_configuration_preserves_default():
    assert not PhysicsConfig(solver="rigid_xpbd").rigid_native_contacts
    assert PhysicsConfig(
        solver="rigid_xpbd", rigid_native_contacts=True
    ).rigid_native_contacts


@pytest.mark.parametrize(
    "native_contacts, graph", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("impact_speed", [0.0, 10.0])
def test_cuda_coupled_contact_force_and_soft_momentum_feedback(
    impact_speed, native_contacts, graph
):
    if not wp.is_cuda_available():
        pytest.skip("CUDA is required by the coupled rigid-XPBD adapter")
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
    support = builder.add_body(
        xform=wp.transform([0, 0, 0.011], wp.quat_identity()),
        mass=0.2,
        inertia=np.diag([0.0003] * 3),
        lock_inertia=True,
        label="support",
    )
    builder.add_shape_box(body=support, hx=0.06, hy=0.06, hz=0.01, cfg=cfg)
    payload = builder.add_body(
        xform=wp.transform([0.16, 0, 0.04], wp.quat_identity()),
        mass=0.05,
        inertia=np.diag([0.00001] * 3),
        lock_inertia=True,
        label="payload",
    )
    builder.add_shape_box(body=payload, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)
    builder.add_soft_grid(
        pos=wp.vec3(-0.02, -0.02, 0.045),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, -impact_speed),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.02,
        cell_y=0.02,
        cell_z=0.02,
        density=1000 if impact_speed else 100,
        k_mu=100000 if impact_speed else 1000,
        k_lambda=200000 if impact_speed else 2000,
        k_damp=0.01,
        particle_radius=0.004,
    )
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke = 10000.0
    model.soft_contact_kd = 10.0
    model.soft_contact_mu = 0.6
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid_xpbd",
                    rigid_native_contacts=native_contacts,
                    use_cuda_graph=graph,
                    cuda_graph_host_callbacks=graph,
                    dt=0.001,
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
        max_feedback = 0.0
        for _ in range(800 if impact_speed else 80):
            simulation.step(1 if impact_speed else 10)
            feedback = simulation.get_coupling_wrenches()
            assert feedback.shape == (model.body_count, 6)
            assert np.isfinite(feedback).all()
            max_feedback = max(
                max_feedback, float(np.linalg.norm(feedback[support, :3]))
            )
            if impact_speed and max_feedback > 50.0:
                break  # Stop at the actual overload, as the application must.
        state = simulation.get_body_state()
        particles = simulation.get_particle_state().position[0]
        assert np.isfinite(particles).all()
        if not impact_speed:
            assert state.position[0, payload, 2] == pytest.approx(0.01, abs=0.003)
        if not impact_speed:
            assert particles[:, 2].min() > 0.015
        assert max_feedback > (50.0 if impact_speed else 0.03)
        contacts = simulation.get_contacts()
        assert len(contacts.shape0) > 0
        assert np.isfinite(contacts.force).all()
        assert np.max(contacts.shape0) < model.shape_count
        assert np.max(contacts.shape1) < model.shape_count
        if not impact_speed:
            assert np.max(np.linalg.norm(contacts.force[:, :3], axis=1)) > 0.05
