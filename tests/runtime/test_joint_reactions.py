import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def test_optional_joint_reaction_measures_supported_mass_and_applied_load():
    builder = newton.ModelBuilder()
    anchor = builder.add_body(
        xform=wp.transform([0.0, 0.0, 0.2], wp.quat_identity()), is_kinematic=True
    )
    body = builder.add_body(
        xform=wp.transform([0.1, 0.0, 0.2], wp.quat_identity()),
        mass=0.1,
        inertia=np.eye(3) * 0.0001,
        lock_inertia=True,
    )
    joint = builder.add_joint_fixed(
        anchor,
        body,
        parent_xform=wp.transform([0.1, 0.0, 0.0], wp.quat_identity()),
        enabled=True,
    )
    model = builder.finalize(device="cpu")
    sim = RigidSimulation(
        model,
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd", dt=0.001, iterations=20, joint_reactions=True
            )
        ),
    )
    try:
        sim.step(100)
        state = sim.get_body_state([body])
        assert abs(state.parent_wrench[0, 0, 2]) == pytest.approx(0.981, rel=0.05)

        def load(_):
            forces = sim.state.body_f.numpy()
            forces[body, 2] -= 30
            sim.state.body_f.assign(forces)

        sim.step(20, before_substep=load)
        assert abs(sim.get_body_state([body]).parent_wrench[0, 0, 2]) > 25
        enabled = model.joint_enabled.numpy()
        enabled[joint] = False
        model.joint_enabled.assign(enabled)
        sim.step(50)
        assert sim.get_body_state([body]).position[0, 0, 2] < 0.195
    finally:
        sim.close()


def test_joint_reaction_option_preserves_positional_config():
    config = PhysicsConfig("xpbd", 0.001, 1, 20, True, "sap", joint_reactions=True)
    assert config.broad_phase == "sap" and config.joint_reactions
