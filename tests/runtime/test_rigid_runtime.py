from __future__ import annotations

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import (
    PhysicsConfig,
    RigidSimulation,
    RigidSimulationConfig,
    SimulationDivergedError,
)


@wp.kernel
def _copy_graph_target(
    destination: wp.array(dtype=wp.float32), source: wp.array(dtype=wp.float32)
):
    destination[0] = source[0]


def _build_hinge_model():
    builder = newton.ModelBuilder()
    link = builder.add_link(label="link")
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.25)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
        target_pos=0.0,
        target_ke=100.0,
        target_kd=10.0,
        actuator_mode=newton.JointTargetMode.POSITION,
        limit_lower=-1.0,
        limit_upper=1.0,
        label="hinge",
    )
    builder.add_articulation([joint], label="test_hinge")
    builder.gravity = 0.0
    return builder.finalize(device="cpu")


def _make_sim(*, configured_substeps: int = 1, solver: str = "xpbd") -> RigidSimulation:
    return RigidSimulation(
        _build_hinge_model(),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver=solver,
                dt=0.001,
                substeps=configured_substeps,
                iterations=4,
            )
        ),
    )


def test_narrow_phase_block_dim_is_validated_and_applied():
    with pytest.raises(ValueError, match="narrow_phase_block_dim"):
        PhysicsConfig(narrow_phase_block_dim=0)
    with pytest.raises(ValueError, match="narrow_phase_block_dim"):
        PhysicsConfig(narrow_phase_block_dim=1025)
    with pytest.raises(ValueError, match="narrow_phase_num_threads"):
        PhysicsConfig(narrow_phase_num_threads=0)
    sim = RigidSimulation(
        _build_hinge_model(),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd", narrow_phase_block_dim=32, narrow_phase_num_threads=4096
            )
        ),
    )
    try:
        assert sim._world.collision_pipeline.block_dim == 32
        assert sim._world.collision_pipeline.num_threads == 4096
        sim._world.refresh_collision_shapes()
        assert sim._world.collision_pipeline.num_threads == 4096
    finally:
        sim.close()


def test_collision_pipeline_uses_configured_pair_settings():
    with pytest.raises(ValueError, match="max_triangle_pairs must be positive"):
        PhysicsConfig(max_triangle_pairs=0)
    assert PhysicsConfig().include_static_kinematic_pairs is False

    sim = RigidSimulation(
        _build_hinge_model(),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd",
                dt=0.001,
                max_triangle_pairs=123_456,
                include_static_kinematic_pairs=True,
            )
        ),
    )
    try:
        assert sim._world.collision_pipeline.narrow_phase.max_triangle_pairs == 123_456
        assert sim._world.collision_pipeline.include_static_kinematic_pairs is True
    finally:
        sim.close()


def _make_two_world_sim(
    *, failure_mode: str = "raise", max_abs_position: float = 1.0e4
):
    builder = newton.ModelBuilder()
    for env_id in range(2):
        builder.begin_world(label=f"env_{env_id}")
        body = builder.add_body(
            xform=wp.transform(
                wp.vec3(float(env_id) * 3.0, 0.0, 1.0), wp.quat_identity()
            ),
            label=f"body_{env_id}",
        )
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()
    model = builder.finalize(device="cpu")
    return RigidSimulation(
        model,
        config=RigidSimulationConfig(
            physics=PhysicsConfig(solver="xpbd", dt=0.001, iterations=4),
            num_envs=2,
            env_origins=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)),
            failure_mode=failure_mode,
            max_abs_position=max_abs_position,
        ),
    )


def test_selected_body_can_disable_gravity_without_affecting_other_bodies():
    builder = newton.ModelBuilder()
    body_ids = []
    for x in (-0.5, 0.5):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        body_ids.append(body)
    model = builder.finalize(device="cpu")
    sim = RigidSimulation(
        model,
        config=RigidSimulationConfig(
            physics=PhysicsConfig(solver="xpbd", dt=0.001, iterations=4),
            gravity_disabled_body_ids=(body_ids[0],),
        ),
    )

    sim.step(100)

    positions = sim.state.body_q.numpy()[:, :3]
    velocities = sim.state.body_qd.numpy()[:, :3]
    assert positions[0, 2] == pytest.approx(1.0, abs=1.0e-6)
    assert velocities[0, 2] == pytest.approx(0.0, abs=1.0e-6)
    assert positions[1, 2] < 0.96
    assert velocities[1, 2] < -0.9


def test_teleport_joints_prescribes_coordinate_velocity_and_fk_state():
    sim = _make_sim()

    sim.teleport_joints([0], position=[0.45], velocity=[0.2])

    for state in (sim._world.state_0, sim._world.state_1):
        assert state.joint_q.numpy()[0] == pytest.approx(0.45)
        assert state.joint_qd.numpy()[0] == pytest.approx(0.2)
        assert np.isfinite(state.body_q.numpy()).all()
        assert np.isfinite(state.body_qd.numpy()).all()
    target = getattr(sim._world.control, "joint_target_q", None)
    if target is None:
        target = sim._world.control.joint_target_pos
    assert target.numpy()[0] == pytest.approx(0.45)


def test_teleport_joints_can_prescribe_kinematic_state_outside_drive_limits():
    sim = _make_sim()

    with pytest.raises(ValueError, match="exceeds a model joint limit"):
        sim.teleport_joints([0], position=[1.1])

    sim.teleport_joints([0], position=[1.1], enforce_limits=False)

    for state in (sim._world.state_0, sim._world.state_1):
        assert state.joint_q.numpy()[0] == pytest.approx(1.1)
    target = getattr(sim._world.control, "joint_target_q", None)
    if target is None:
        target = sim._world.control.joint_target_pos
    assert target.numpy()[0] == pytest.approx(1.1)


def test_selected_body_can_be_toggled_kinematic():
    sim = _make_sim()

    sim.set_bodies_kinematic([0])

    flags = int(sim.model.body_flags.numpy()[0])
    assert flags & int(newton.BodyFlags.KINEMATIC)
    sim.set_bodies_kinematic([0], False)
    flags = int(sim.model.body_flags.numpy()[0])
    assert not flags & int(newton.BodyFlags.KINEMATIC)


def test_headless_step_keeps_state_view_on_active_buffer():
    sim = _make_sim()
    view = sim.state
    initial_buffer = view.body_q

    sim.step()

    assert sim.viewer is None
    assert sim.state is view
    assert view.body_q is sim._world.state.body_q
    assert view.body_q is not initial_buffer
    assert view.frame == 1
    assert view.time == pytest.approx(0.001)


def test_snapshot_reset_restores_state_control_and_clock():
    sim = _make_sim(solver="rigid")
    initial = sim.state.snapshot()
    sim.set_joint_targets([0], [0.6], velocity=[0.0])
    for _ in range(40):
        sim.step()

    assert sim.frame == 40
    assert not np.allclose(sim.state.joint_q.numpy(), initial.joint_q)

    sim.reset([0], initial)

    np.testing.assert_allclose(sim.state.body_q.numpy(), initial.body_q)
    np.testing.assert_allclose(sim.state.body_qd.numpy(), initial.body_qd)
    np.testing.assert_allclose(sim.state.joint_q.numpy(), initial.joint_q)
    np.testing.assert_allclose(sim.state.joint_qd.numpy(), initial.joint_qd)
    target = getattr(sim._world.control, "joint_target_q", None)
    if target is None:
        target = sim._world.control.joint_target_pos
    np.testing.assert_allclose(
        target.numpy()[initial.joint_target_position_indices],
        initial.joint_target_position,
    )
    assert sim.frame == 0
    assert sim.time == 0.0
    assert sim.get_contacts().count == 0


def test_settled_state_can_be_promoted_to_zero_clock_reset_baseline():
    sim = _make_sim(solver="rigid")
    sim.set_joint_targets([0], [0.4])
    sim.step(20)
    settled = sim.state.joint_q.numpy().copy()

    baseline = sim.adopt_current_state_as_reset()

    assert baseline.frame == 0
    assert baseline.time == 0.0
    assert sim.frame == 0
    assert sim.time == 0.0
    sim.set_joint_targets([0], [-0.4])
    sim.step(20)
    sim.reset()
    np.testing.assert_allclose(sim.state.joint_q.numpy(), settled)
    assert sim.frame == 0
    assert sim.time == 0.0


def test_partial_reset_does_not_change_another_world_state_or_global_clock():
    sim = _make_two_world_sim()
    initial_env0 = sim.state.snapshot([0])
    sim.step(5)
    env1_before = sim.state.snapshot([1])
    frame_before = sim.frame
    time_before = sim.time

    sim.reset([0])

    env0_after = sim.state.snapshot([0])
    env1_after = sim.state.snapshot([1])
    np.testing.assert_allclose(env0_after.body_q, initial_env0.body_q)
    np.testing.assert_allclose(env0_after.body_qd, initial_env0.body_qd)
    np.testing.assert_allclose(env1_after.body_q, env1_before.body_q)
    np.testing.assert_allclose(env1_after.body_qd, env1_before.body_qd)
    assert sim.frame == frame_before
    assert sim.time == time_before


def test_body_teleport_and_shape_activation_are_environment_local():
    sim = _make_two_world_sim()
    env_zero_before = sim.state.snapshot([0])
    original_flags = sim.model.shape_flags.numpy().copy()
    isolated_q = np.asarray(
        [[[3.0, 0.0, -1000.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32
    )

    sim.teleport_bodies(
        [[1]],
        body_q=isolated_q,
        body_qd=np.zeros((1, 1, 6), dtype=np.float32),
        env_ids=[1],
    )
    sim.set_shapes_active([1], False)

    np.testing.assert_array_equal(
        sim.state.snapshot([0]).body_q, env_zero_before.body_q
    )
    np.testing.assert_allclose(
        sim.get_body_state([[1]], env_ids=[1]).position, isolated_q[..., :3]
    )
    assert int(sim.model.shape_flags.numpy()[1]) == 0
    assert int(sim.model.shape_flags.numpy()[0]) == int(original_flags[0])

    sim.set_shapes_active([1], True)

    assert int(sim.model.shape_flags.numpy()[1]) == int(original_flags[1])


def test_isolate_failure_mode_resets_only_bad_world_and_supports_recovery():
    sim = _make_two_world_sim(failure_mode="isolate", max_abs_position=10.0)
    body_q = sim.state.body_q.numpy()
    body_q[1, 0] = 100.0
    sim.state.body_q.assign(body_q)

    sim.step()

    assert sim.failed_env_ids == (1,)
    assert sim.latest_diagnostics[0].stable
    assert sim.latest_diagnostics[1].issues == ("body_position_out_of_bounds",)
    assert np.isfinite(sim.state.body_q.numpy()).all()
    np.testing.assert_allclose(
        sim.get_body_state([[1]], env_ids=[1]).position[0, 0], [3.0, 0.0, 1.0]
    )

    sim.recover([1])

    assert sim.failed_env_ids == ()


def test_contact_capacity_overflow_fails_with_configuration_guidance():
    builder = newton.ModelBuilder()
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
    )
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_ground_plane()
    sim = RigidSimulation(
        builder.finalize(device="cpu"),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd",
                dt=0.001,
                rigid_contact_max=1,
            )
        ),
    )

    with pytest.raises(SimulationDivergedError, match="rigid_contact_max"):
        sim.step()


def test_xpbd_joint_state_tracks_the_actuated_body_pose():
    sim = _make_sim()
    sim.set_joint_targets([0], [0.6])

    for _ in range(40):
        sim.step()

    joint_position = float(sim.get_joint_state([0]).position[0, 0])
    assert joint_position > 0.05
    assert joint_position < 0.7


def test_step_invokes_control_callback_before_each_substep():
    sim = _make_sim()
    calls = []

    def update_target(substep: int) -> None:
        calls.append(substep)
        sim.set_joint_targets([0], [0.2 * (substep + 1)])

    sim.step(3, before_substep=update_target)

    assert calls == [0, 1, 2]
    assert sim.frame == 1
    assert sim.time == pytest.approx(0.003)


@pytest.mark.parametrize("substeps", [1, 2, 3, 4])
def test_odd_and_even_substeps_advance_exact_clock(substeps: int):
    sim = _make_sim(configured_substeps=substeps)

    sim.step(substeps)

    assert sim.frame == 1
    assert sim.time == pytest.approx(0.001 * substeps)
    assert np.isfinite(sim.state.body_q.numpy()).all()
    assert np.isfinite(sim.state.joint_q.numpy()).all()


def test_body_joint_and_link_queries_use_fixed_shapes_and_xyzw():
    sim = _make_sim()

    bodies = sim.get_body_state([0])
    joints = sim.get_joint_state([0])
    links = sim.get_link_pose([0])

    assert bodies.position.shape == (1, 1, 3)
    assert bodies.orientation.shape == (1, 1, 4)
    assert bodies.linear_velocity.shape == (1, 1, 3)
    assert bodies.angular_velocity.shape == (1, 1, 3)
    assert joints.position.shape == (1, 1)
    assert joints.velocity.shape == (1, 1)
    np.testing.assert_allclose(links.position, bodies.position)
    np.testing.assert_allclose(links.orientation, bodies.orientation)
    np.testing.assert_allclose(bodies.orientation[0, 0], [0.0, 0.0, 0.0, 1.0])


def test_joint_query_accepts_distinct_coordinate_and_dof_indices():
    builder = newton.ModelBuilder()
    free_body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    )
    builder.add_shape_box(body=free_body, hx=0.1, hy=0.1, hz=0.1)
    link = builder.add_link(label="hinge_link")
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=wp.vec3(0.0, 0.0, 1.0),
        label="hinge",
    )
    builder.add_articulation([joint], label="hinge_articulation")
    q_index = builder.joint_q_start[joint]
    qd_index = builder.joint_qd_start[joint]
    assert q_index != qd_index
    builder.joint_q[q_index] = 0.25
    sim = RigidSimulation(
        builder.finalize(device="cpu"),
        config=RigidSimulationConfig(physics=PhysicsConfig(solver="xpbd", dt=0.001)),
    )

    state = sim.get_joint_state(
        joint_ids=[qd_index],
        position_ids=[q_index],
    )

    np.testing.assert_allclose(state.position, [[0.25]])
    assert state.velocity.shape == (1, 1)


def test_coord_layout_control_maps_one_dof_targets_after_free_joint():
    if not hasattr(newton, "use_coord_layout_targets"):
        pytest.skip("Newton does not expose coord-layout controls")
    previous = newton.use_coord_layout_targets
    newton.use_coord_layout_targets = True
    try:
        builder = newton.ModelBuilder()
        free_body = builder.add_body()
        builder.add_shape_box(free_body, hx=0.1, hy=0.1, hz=0.1)
        link = builder.add_link(label="hinge_link")
        joint = builder.add_joint_revolute(
            parent=-1,
            child=link,
            axis=wp.vec3(0.0, 0.0, 1.0),
            target_ke=100.0,
            target_kd=10.0,
            label="hinge",
        )
        builder.add_articulation([joint], label="hinge_articulation")
        q_index = builder.joint_q_start[joint]
        qd_index = builder.joint_qd_start[joint]
        sim = RigidSimulation(
            builder.finalize(device="cpu"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(solver="xpbd", dt=0.001)
            ),
        )

        sim.set_joint_targets([qd_index], [0.4])

        target = sim._world.control.joint_target_q.numpy()
        assert target.shape[0] == sim.model.joint_coord_count
        assert target[q_index] == pytest.approx(0.4)
    finally:
        newton.use_coord_layout_targets = previous


@pytest.mark.parametrize(
    ("position", "error"),
    [
        ([np.nan], "finite"),
        ([1.5], "limit"),
    ],
)
def test_joint_target_validation(position, error):
    sim = _make_sim()

    with pytest.raises(ValueError, match=error):
        sim.set_joint_targets([0], position)


def test_sparse_target_scatter_reuses_device_buffers_and_counts_only_values():
    sim = _make_sim()

    sim.set_joint_targets([0], [0.2])
    sim.set_joint_targets([0], [0.4])

    diagnostics = sim.device_transfer_diagnostics
    assert diagnostics == {
        "joint_target_transfer_count": 2,
        "joint_target_transfer_bytes": 8,
        "joint_target_scatter_plans": 1,
    }


def test_device_resident_joint_target_scatter_accepts_native_warp_arrays():
    sim = _make_sim()
    target = getattr(sim._world.control, "joint_target_q", None)
    target = target if target is not None else sim._world.control.joint_target_pos
    ids = wp.array([0], dtype=wp.int32, device=sim.model.device)
    values = wp.array([0.35], dtype=wp.float32, device=sim.model.device)

    sim.set_joint_targets_device(ids, values)

    assert float(target.numpy()[0]) == pytest.approx(0.35)


@pytest.mark.gpu
@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable")
def test_cuda_graph_matches_uncaptured_runtime_and_survives_reset():
    def make_cuda_sim(use_cuda_graph: bool) -> RigidSimulation:
        builder = newton.ModelBuilder()
        link = builder.add_link(label="link")
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.25)
        joint = builder.add_joint_revolute(
            parent=-1,
            child=link,
            axis=wp.vec3(0.0, 1.0, 0.0),
            target_ke=100.0,
            target_kd=10.0,
            limit_lower=-1.0,
            limit_upper=1.0,
        )
        builder.add_articulation([joint])
        builder.gravity = 0.0
        return RigidSimulation(
            builder.finalize(device="cuda:0"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="xpbd",
                    dt=0.001,
                    substeps=1,
                    iterations=4,
                    use_cuda_graph=use_cuda_graph,
                )
            ),
        )

    graph = make_cuda_sim(True)
    direct = make_cuda_sim(False)
    assert graph.cuda_graph_enabled
    assert not direct.cuda_graph_enabled
    graph_ptr = graph.state.body_q.ptr
    graph.set_joint_targets([0], [0.4])
    direct.set_joint_targets([0], [0.4])
    for _ in range(10):
        graph.step(1)
        direct.step(1)

    np.testing.assert_allclose(
        graph.state.body_q.numpy(), direct.state.body_q.numpy(), atol=1.0e-5
    )
    graph.reset()
    assert graph.state.body_q.ptr == graph_ptr
    graph.step(1)
    assert np.isfinite(graph.state.body_q.numpy()).all()


@pytest.mark.gpu
@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable")
def test_cuda_graph_can_capture_fixed_shape_gpu_preparation_after_construction():
    def make_cuda_sim(
        *, use_cuda_graph: bool, capture_on_init: bool
    ) -> RigidSimulation:
        builder = newton.ModelBuilder()
        link = builder.add_link(label="link")
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.25)
        joint = builder.add_joint_revolute(
            parent=-1,
            child=link,
            axis=wp.vec3(0.0, 1.0, 0.0),
            target_ke=100.0,
            target_kd=10.0,
            limit_lower=-1.0,
            limit_upper=1.0,
        )
        builder.add_articulation([joint])
        builder.gravity = 0.0
        return RigidSimulation(
            builder.finalize(device="cuda:0"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="xpbd",
                    dt=0.001,
                    substeps=2,
                    iterations=4,
                    use_cuda_graph=use_cuda_graph,
                    cuda_graph_capture_on_init=capture_on_init,
                )
            ),
        )

    graph = make_cuda_sim(use_cuda_graph=True, capture_on_init=False)
    direct = make_cuda_sim(use_cuda_graph=False, capture_on_init=False)
    source = wp.zeros(1, dtype=wp.float32, device="cuda:0")
    target = getattr(graph._world.control, "joint_target_q", None)
    target = target if target is not None else graph._world.control.joint_target_pos

    assert not graph.cuda_graph_enabled
    graph.capture_cuda_graph(
        before_substep=lambda _: wp.launch(
            _copy_graph_target,
            dim=1,
            inputs=(target, source),
            device="cuda:0",
        )
    )
    assert graph.cuda_graph_enabled
    source.assign(np.asarray([0.4], dtype=np.float32))
    direct.set_joint_targets([0], [0.4])
    for _ in range(10):
        graph.step(2)
        direct.step(2)

    np.testing.assert_allclose(
        graph.state.body_q.numpy(), direct.state.body_q.numpy(), atol=1.0e-5
    )


def test_close_is_idempotent_and_prevents_further_steps():
    sim = _make_sim()

    sim.close()
    sim.close()

    with pytest.raises(RuntimeError, match="closed"):
        sim.step()
