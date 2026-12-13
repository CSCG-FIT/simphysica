"""A body authored kinematic must regain actual dynamics when released."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_authored_kinematic_body_falls_after_release(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    builder = newton.ModelBuilder()
    body = builder.add_body(
        xform=wp.transform([0, 0, 1], wp.quat_identity()), is_kinematic=True
    )
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    with closing(
        RigidSimulation(
            builder.finalize(device=device),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(solver="xpbd", dt=0.001)
            ),
        )
    ) as sim:
        sim.step(50)
        np.testing.assert_allclose(
            sim.get_body_state().position[0, body], [0, 0, 1], atol=1e-6
        )
        sim.set_bodies_kinematic([body], False)
        sim.step(100)
        assert sim.get_body_state().position[0, body, 2] < 0.97
        flags = int(sim.model.body_flags.numpy()[body])
        assert flags & int(newton.BodyFlags.DYNAMIC)
        assert not flags & int(newton.BodyFlags.KINEMATIC)
