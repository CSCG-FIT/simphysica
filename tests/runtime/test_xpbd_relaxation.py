"""Redundant native guides retain a stable common axis under an external load."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize(
    "name",
    [
        "xpbd_joint_linear_relaxation",
        "xpbd_joint_angular_relaxation",
        "xpbd_rigid_contact_relaxation",
    ],
)
@pytest.mark.parametrize("value", [0, -0.1, 1.01, float("nan"), float("inf")])
def test_joint_relaxation_rejects_invalid_correction_factors(name, value):
    with pytest.raises(ValueError, match=name):
        PhysicsConfig(**{name: value})


def test_joint_relaxation_preserves_legacy_positional_arguments():
    config = PhysicsConfig("xpbd", 0.001, 1, 20, True, "sap")
    assert config.broad_phase == "sap"
    assert config.xpbd_joint_linear_relaxation == 0.7
    assert config.xpbd_joint_angular_relaxation == 0.4


def test_eight_parallel_cylindrical_constraints_remain_stable_and_report_load():
    builder = newton.ModelBuilder()
    fixed = builder.add_body(label="socket", is_kinematic=True)
    moving = builder.add_body(
        label="plug", mass=0.018, inertia=np.eye(3) * 2e-6, lock_inertia=True
    )
    for row in [-0.00127, 0.00127]:
        for column in [-0.00381, -0.00127, 0.00127, 0.00381]:
            anchor = wp.transform([column, row, 0], wp.quat_identity())
            builder.add_joint_d6(
                fixed,
                moving,
                parent_xform=anchor,
                child_xform=anchor,
                linear_axes=[
                    newton.ModelBuilder.JointDofConfig(
                        axis=wp.vec3(0, 0, 1),
                        limit_lower=-0.008,
                        limit_upper=0.003,
                        target_ke=0,
                        target_kd=0,
                    )
                ],
                angular_axes=[
                    newton.ModelBuilder.JointDofConfig(
                        axis=wp.vec3(0, 0, 1),
                        limit_lower=-100,
                        limit_upper=100,
                        target_ke=0,
                        target_kd=0,
                    )
                ],
            )
    with closing(
        RigidSimulation(
            builder.finalize(device="cpu"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="xpbd",
                    dt=0.001,
                    iterations=80,
                    joint_reactions=True,
                    xpbd_joint_linear_relaxation=0.0875,
                    xpbd_joint_angular_relaxation=0.05,
                )
            ),
        )
    ) as sim:

        def load(_):
            forces = sim.state.body_f.numpy()
            forces[moving, 0] += 1.0
            sim.state.body_f.assign(forces)

        sim.step(100, before_substep=load)
        state = sim.get_body_state([moving])
        # The 8 mm travel stop and common axis are analytic geometry. Tolerances
        # cover float32 correction residuals, not millimeter-scale guide drift.
        np.testing.assert_allclose(state.position[0, 0], [0, 0, -0.008], atol=2e-5)
        assert abs(state.parent_wrench[0, 0, 0]) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_angular_damping_rejects_nonphysical_values(value):
    with pytest.raises(ValueError, match="xpbd_angular_damping"):
        PhysicsConfig(xpbd_angular_damping=value)
