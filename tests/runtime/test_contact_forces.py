"""Solved force measurements must agree with a body's static weight."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize("enabled", [False, True])
def test_contact_force_opt_in_and_static_weight(enabled):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    sphere = builder.add_body(
        xform=wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity())
    )
    builder.add_shape_sphere(sphere, radius=0.05)
    model = builder.finalize(device="cpu")
    sim = RigidSimulation(
        model,
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd", dt=0.001, iterations=10, contact_forces=enabled
            )
        ),
    )
    try:
        sim.step(substeps=100)
        contacts = sim.get_contacts()
        assert contacts.count > 0
        if not enabled:
            assert contacts.force is None
            return
        assert contacts.force.shape == (contacts.count, 6)
        assert np.isfinite(contacts.force).all()
        force = np.abs(contacts.force[:, 2]).sum()
        expected = float(model.body_mass.numpy()[sphere]) * 9.81
        # XPBD reports solver impulse estimates; the settled sphere has one
        # supporting contact so the estimate should closely match static weight.
        assert force == pytest.approx(expected, rel=0.05)
        contacts.force[:] = 0
        assert np.linalg.norm(sim.get_contacts().force) > 0
    finally:
        sim.close()
