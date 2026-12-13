"""Captured observers sample solved state/contacts without a host readback."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@wp.kernel
def sample(
    poses: wp.array(dtype=wp.transform),
    count: wp.array(dtype=wp.int32),
    result: wp.array(dtype=wp.vec2),
    cursor: wp.array(dtype=wp.int32),
):
    i = cursor[0]
    result[i] = wp.vec2(wp.transform_get_translation(poses[1])[2], float(count[0]))
    cursor[0] = i + 1


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["xpbd", "rigid"])
def test_observer_sees_each_solved_substep_with_live_host_hooks(solver):
    builder = newton.ModelBuilder()
    floor = builder.add_body(is_kinematic=True)
    builder.add_shape_box(floor, hx=1, hy=1, hz=0.01)
    body = builder.add_body(xform=wp.transform([0, 0, 0.08], wp.quat_identity()))
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    sim = RigidSimulation(
        builder.finalize(device="cuda:0"),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver=solver,
                dt=0.001,
                contact_forces=True,
                use_cuda_graph=True,
                cuda_graph_host_callbacks=True,
                cuda_graph_capture_on_init=False,
            )
        ),
    )
    result = wp.zeros(256, dtype=wp.vec2, device=sim.device)
    cursor = wp.zeros(1, dtype=wp.int32, device=sim.device)
    calls = []
    try:
        buffers = sim.get_contact_buffers()
        assert buffers.force is not None
        assert sim.get_coupling_wrench_buffer() is None

        def observe(i):
            calls.append(i)
            wp.launch(
                sample,
                1,
                inputs=[sim.state.body_q, buffers.count, result, cursor],
                device=sim.device,
            )

        sim.capture_cuda_graph(after_substep=observe)
        cursor.zero_()  # Capture is not a recorded physics sample.
        host = []
        for i in range(200):
            sim.step(before_substep=lambda _: None)
            host.append(
                [sim.get_body_state().position[0, body, 2], sim.get_contacts().count]
            )
        assert calls == [0]  # Python callback is captured once, never replayed.
        assert int(cursor.numpy()[0]) == 200
        np.testing.assert_array_equal(result.numpy()[:200], host)
        assert max(row[1] for row in host) > 0
        assert host[0][0] > host[80][0]
    finally:
        sim.close()


def test_contact_cpu_snapshot_transfers_only_active_prefix(monkeypatch):
    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    with_sim = RigidSimulation(
        builder.finalize(device="cpu"),
        config=RigidSimulationConfig(physics=PhysicsConfig(contact_forces=True)),
    )
    try:
        buffers = with_sim.get_contact_buffers()
        # Tail contents are deliberately invalid, but outside the active prefix.
        buffers.count.assign(np.array([0], dtype=np.int32))
        buffers.force.fill_(wp.spatial_vector(float("nan")))
        transfers = []
        original = wp.array.numpy

        def track(array):
            transfers.append(array.size)
            return original(array)

        monkeypatch.setattr(wp.array, "numpy", track)
        result = with_sim.get_contacts()
        assert max(transfers) <= 1  # Count scalar plus empty views, not capacity.
        assert result.count == 0
        assert result.force.shape == (0, 6)
    finally:
        with_sim.close()
