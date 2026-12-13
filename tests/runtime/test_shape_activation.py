"""Changing collision flags must change contacts, not just the model bitfield."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def make_sim(broad_phase="sap", device="cpu", graph=False):
    builder = newton.ModelBuilder()
    floor = builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform([0, 0, 0.08], wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.02)
    sim = RigidSimulation(
        builder.finalize(device=device),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd", broad_phase=broad_phase, dt=0.002, use_cuda_graph=graph
            )
        ),
    )
    return sim, floor, body


def test_collision_disable_and_enable_rebuilds_the_candidate_set():
    sim, floor, body = make_sim()
    try:
        sim.set_shapes_active([floor], False)
        sim.step(150)
        assert sim.get_contacts().count == 0
        assert sim.get_body_state().position[0, body, 2] < -0.05
        sim.set_shapes_active([floor], True)
        sim.teleport_bodies(
            [body],
            body_q=np.array([[0, 0, 0.08, 0, 0, 0, 1]]),
            body_qd=np.zeros((1, 6)),
        )
        sim.step(250)
        assert sim.get_contacts().count > 0
        assert sim.get_body_state().position[0, body, 2] == pytest.approx(
            0.02, abs=0.0005
        )
    finally:
        sim.close()


def test_shape_notification_can_disable_contacts_without_hiding_the_shape():
    sim, floor, body = make_sim()
    try:
        flags = sim.model.shape_flags.numpy()
        flags[floor] = int(flags[floor]) & ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        sim.model.shape_flags.assign(flags)
        sim.notify_newton_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        sim.step(150)
        assert sim.get_contacts().count == 0
        assert sim.get_body_state().position[0, body, 2] < -0.05
    finally:
        sim.close()


def test_collision_rebuild_requires_explicit_graph_recapture():
    if not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    sim, floor, body = make_sim(device="cuda:0", graph=True)
    try:
        assert sim.cuda_graph_enabled
        sim.set_shapes_active([floor], False)
        assert not sim.cuda_graph_enabled
        with pytest.raises(RuntimeError, match="recapture"):
            sim.step()
        sim.capture_cuda_graph()
        for _ in range(150):
            sim.step()
        assert sim.get_body_state().position[0, body, 2] < -0.05
        assert sim.get_contacts().count == 0
    finally:
        sim.close()
