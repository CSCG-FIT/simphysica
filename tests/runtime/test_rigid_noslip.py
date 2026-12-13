"""The runtime preserves no-slip options and executes the GPU post-solver."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_noslip_rejects_invalid_iterations(value):
    with pytest.raises(ValueError, match="noslip_iterations"):
        PhysicsConfig(noslip_iterations=value)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_noslip_rejects_invalid_tolerance(value):
    with pytest.raises(ValueError, match="noslip_tolerance"):
        PhysicsConfig(noslip_tolerance=value)


def test_noslip_requires_supported_solver_and_integrator():
    with pytest.raises(ValueError, match="rigid solver"):
        PhysicsConfig(solver="xpbd", noslip_iterations=3)
    with pytest.raises(ValueError, match="discrete"):
        PhysicsConfig(integrator="discrete", noslip_iterations=3)


def _sphere_model(worlds=1, *, kinematic_support=False):
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0, mu=1, ke=20000, kd=100)
    for world in range(worlds):
        builder.begin_world(label=f"world_{world}")
        if kinematic_support:
            support = builder.add_body(
                is_kinematic=True,
                mass=1,
                inertia=np.eye(3),
                lock_inertia=True,
            )
            builder.add_shape_box(
                support,
                hx=1,
                hy=1,
                hz=0.02,
                xform=wp.transform([0, 0, -0.02], wp.quat_identity()),
                cfg=cfg,
            )
        else:
            builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(
            xform=wp.transform([0, 0, 0.099], wp.quat_identity()),
            mass=1,
            inertia=np.eye(3) * 0.004,
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
        builder.end_world()
    model = builder.finalize(device="cuda:0")
    model.gravity.assign(np.tile([3, 0, -9.81], (worlds, 1)).astype(np.float32))
    return model


@pytest.mark.gpu
@pytest.mark.parametrize("kinematic_support", [False, True])
def test_noslip_reduces_slip_and_matches_graph(kinematic_support):
    by_capture = {}
    for captured in [False, True]:
        velocities = []
        for iterations in [0, 3]:
            with closing(
                RigidSimulation(
                    _sphere_model(kinematic_support=kinematic_support),
                    config=RigidSimulationConfig(
                        physics=PhysicsConfig(
                            rigid_native_contacts=True,
                            noslip_iterations=iterations,
                            noslip_tolerance=0,
                            impratio=3,
                            contact_forces=True,
                            dt=0.001,
                            iterations=100,
                            use_cuda_graph=captured,
                        )
                    ),
                )
            ) as sim:
                backend = sim.backend_solver
                assert backend.rigid_model.opt.noslip_iterations == iterations
                np.testing.assert_array_equal(
                    backend.rigid_model.opt.noslip_tolerance.numpy(), 0
                )
                sim.step()
                velocity = backend.rigid_data.qvel.numpy()[0].copy()
                contacts = sim.get_contacts()
                assert contacts.count > 0
                assert np.isfinite(contacts.force).all()
                assert np.linalg.norm(contacts.force) > 0.0
                velocities.append(velocity)
        assert np.max(np.abs(velocities[1] - velocities[0])) > 1e-6
        by_capture[captured] = velocities
    np.testing.assert_allclose(by_capture[True][0], by_capture[False][0], atol=1e-6)
    np.testing.assert_allclose(by_capture[True][1], by_capture[False][1], atol=1e-6)


@pytest.mark.gpu
def test_noslip_batched_worlds_keep_independent_gravity_and_contacts():
    model = _sphere_model(worlds=2)
    gravity = np.array([[3, 0, -9.81], [-3, 0, -9.81]], dtype=np.float32)
    model.gravity.assign(gravity)
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    rigid_native_contacts=True,
                    noslip_iterations=3,
                    noslip_tolerance=0,
                    impratio=3,
                    contact_forces=True,
                    dt=0.001,
                    iterations=100,
                    use_cuda_graph=True,
                ),
                num_envs=2,
            ),
        )
    ) as sim:
        backend = sim.backend_solver
        sim.step()
        vel = backend.rigid_data.qvel.numpy()
        assert np.isfinite(vel).all()
        np.testing.assert_allclose(vel[0, 0], -vel[1, 0], atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(vel[0, 2], vel[1, 2], atol=1e-5, rtol=1e-4)
        assert sim.get_contacts().count == 2
