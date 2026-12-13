"""Joint equality constraints keep their meaning across the backend boundary."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_multiple_mimic_constraints_follow_updates_and_captured_steps(device):
    builder = newton.ModelBuilder(gravity=0)
    joints = []
    for index in range(3):
        body = builder.add_link(
            xform=wp.transform([index * 0.5, 0, 0], wp.quat_identity()),
            mass=1,
            inertia=np.eye(3) * 0.01,
            lock_inertia=True,
        )
        joint = builder.add_joint_prismatic(
            parent=-1,
            child=body,
            parent_xform=wp.transform([index * 0.5, 0, 0], wp.quat_identity()),
            axis=wp.vec3(1, 0, 0),
            target_ke=1000 if index == 0 else 0,
            target_kd=50 if index == 0 else 0,
            limit_lower=-1,
            limit_upper=1,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        builder.add_articulation([joint])
        joints.append(joint)
    builder.add_constraint_mimic(joints[1], joints[0], coef1=-1)
    builder.add_constraint_mimic(joints[2], joints[0], coef1=2)
    with closing(
        RigidSimulation(
            builder.finalize(device=device),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    dt=0.001,
                    use_cuda_graph=device != "cpu",
                    cuda_graph_host_callbacks=device != "cpu",
                )
            ),
        )
    ) as sim:
        for multiplier in (2, 1):
            coefficients = sim.model.constraint_mimic_coef1.numpy()
            coefficients[1] = multiplier
            sim.model.constraint_mimic_coef1.assign(coefficients)
            sim.notify_newton_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
            sim.set_joint_targets([0], [0.02])
            sim.step(1000)
            q = sim.get_joint_state().position[0]
            assert q[0] > 0.01
            # Settled soft equalities: 0.1 mm bounds the remaining constraint
            # deformation, independently of the backend's storage layout.
            assert q[1] == pytest.approx(-q[0], abs=1e-4)
            assert q[2] == pytest.approx(multiplier * q[0], abs=1e-4)
