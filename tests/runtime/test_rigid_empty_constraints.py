"""Leaving contact must remove its force, including with sparse Jacobians."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.gpu
def test_contact_free_step_after_contact_has_only_gravity():
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA rigid solver")
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0, ke=200000, kd=100, gap=0.0001)
    builder.add_ground_plane(cfg=cfg)
    ids = []
    # >60 DoFs selects the sparse Jacobian path where the stale-force bug lived.
    for index in range(11):
        body = builder.add_body(
            label=f"ball_{index}",
            xform=wp.transform(
                [index * 0.12, 0, 0.04 if index == 0 else 1], wp.quat_identity()
            ),
            mass=0.1,
            inertia=np.eye(3) * 0.000016,
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=0.02, cfg=cfg)
        ids.append(body)
    with closing(
        RigidSimulation(
            builder.finalize(device="cuda:0"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    rigid_native_contacts=True,
                    contact_forces=True,
                    dt=0.002,
                    iterations=30,
                    rigid_contact_max=512,
                    nconmax=512,
                    njmax=2048,
                )
            ),
        )
    ) as sim:
        contacted = False
        for _ in range(150):
            sim.step()
            contact = sim.get_contacts()
            if contact.count and np.linalg.norm(contact.force) > 0.05:
                contacted = True
            state = sim.get_body_state([ids[0]])
            if contacted and contact.count == 0 and state.position[0, 0, 2] > 0.02015:
                before = state.linear_velocity[0, 0].copy()
                sim.step()
                assert sim.get_contacts().count == 0
                after = sim.get_body_state([ids[0]]).linear_velocity[0, 0]
                np.testing.assert_allclose(
                    after - before, [0, 0, -9.81 * 0.002], atol=2e-5
                )
                break
        else:
            pytest.fail("Fixture did not leave its supporting contact")
