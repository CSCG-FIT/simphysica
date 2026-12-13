"""One-step CUDA graphs preserve live hooks, applied forces and contact samples."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@wp.kernel
def push(forces: wp.array(dtype=wp.spatial_vector), body: int, force: float):
    forces[body] = wp.spatial_vector(wp.vec3(force, 0.0, 0.0), wp.vec3())


def rollout(graph, solver):
    builder = newton.ModelBuilder()
    floor = builder.add_body(is_kinematic=True)
    builder.add_shape_box(floor, hx=1, hy=1, hz=0.01)
    body = builder.add_body(xform=wp.transform([0, 0, 0.06], wp.quat_identity()))
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    sim = RigidSimulation(
        builder.finalize(device="cuda:0"),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver=solver,
                dt=0.001,
                iterations=8,
                contact_forces=True,
                use_cuda_graph=graph,
                cuda_graph_host_callbacks=graph,
            )
        ),
    )
    hooks = []
    positions = []
    counts = []
    speeds = []
    try:

        def before(i):
            hooks.append(i)
            counts.append(sim.get_contacts().count)
            wp.launch(
                push,
                1,
                # Below this 64 g cube's tipping load (~0.628 N), so edge
                # impacts do not amplify parallel contact-order roundoff.
                # The test still requires every force hook and contact sample.
                inputs=[sim.state.body_f, body, 0.5 if i < 100 else 0.0],
                device="cuda:0",
            )

        for _ in range(2):
            sim.step(200, before_substep=before)
            positions.append(sim.get_body_state().position.copy())
            speeds.append(sim.get_body_state().linear_velocity.copy())
        assert sim.cuda_graph_enabled is graph
        return np.array(positions), np.array(speeds), hooks, counts
    finally:
        sim.close()


@pytest.mark.parametrize("solver", ["xpbd", "rigid"])
def test_graph_replays_every_hook_without_erasing_force_or_missing_contact(solver):
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    plain = rollout(False, solver)
    graph = rollout(True, solver)
    np.testing.assert_allclose(graph[0], plain[0], atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(graph[1], plain[1], atol=2e-5, rtol=2e-4)
    assert graph[2] == plain[2] == list(range(200)) * 2
    assert max(graph[3]) > 0
    assert graph[0][-1, 0, 1, 0] > 0.005


@pytest.mark.parametrize("on_init", [True, False])
def test_captured_graph_is_instantiated_before_its_first_launch(on_init):
    # Lazy instantiation at the first launch let device work in between (a
    # Vulkan camera render in a tea-steeping scene) make cudaGraphInstantiate fail.
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform([0, 0, 0.06], wp.quat_identity()))
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    sim = RigidSimulation(
        builder.finalize(device="cuda:0"),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="rigid",
                dt=0.001,
                use_cuda_graph=True,
                cuda_graph_host_callbacks=not on_init,
                cuda_graph_capture_on_init=on_init,
            )
        ),
    )
    try:
        if not on_init:
            sim.capture_cuda_graph()
        assert sim.cuda_graph_enabled
        assert sim._world._graph.graph_exec is not None
    finally:
        sim.close()


def test_host_graph_configuration_requires_single_step_and_enabled_graph():
    with pytest.raises(ValueError):
        PhysicsConfig(cuda_graph_host_callbacks=True)
    with pytest.raises(ValueError):
        PhysicsConfig(use_cuda_graph=True, cuda_graph_host_callbacks=True, substeps=2)
