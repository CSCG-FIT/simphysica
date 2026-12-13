"""Frame checkpoint policy and hard-crash restart contracts."""

import os
from functools import partial

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import (
    CheckpointSession,
    CheckpointWorkerCrashedError,
    CheckpointWorkerError,
    PhysicsConfig,
    RigidSimulation,
    RigidSimulationConfig,
    load_checkpoint,
    run_supervised,
)


def build_checkpoint_pendulum_scene(device: str = "cpu") -> newton.Model:
    builder = newton.ModelBuilder()
    link = builder.add_link(label="link")
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.25)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
        target_ke=100.0,
        target_kd=10.0,
        actuator_mode=newton.JointTargetMode.POSITION,
        label="hinge",
    )
    builder.add_articulation([joint])
    builder.gravity = 0.0
    return builder.finalize(device=device)


def build_simulation() -> RigidSimulation:
    return RigidSimulation(
        build_checkpoint_pendulum_scene(),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(
                solver="xpbd",
                dt=0.001,
                iterations=4,
                broad_phase="sap",
            )
        ),
    )


def scripted_control(simulation: RigidSimulation) -> None:
    simulation.set_joint_targets([0], [0.1 * simulation.frame])


def crash_once(simulation: RigidSimulation, *, marker: str) -> None:
    scripted_control(simulation)
    if simulation.frame == 5 and not os.path.exists(marker):
        with open(marker, "x", encoding="utf-8"):
            pass
        os._exit(23)


def crash_always(_simulation: RigidSimulation) -> None:
    os._exit(24)


def crash_during_save_once(simulation: RigidSimulation, *, marker: str) -> None:
    scripted_control(simulation)
    if simulation.frame == 1 and not os.path.exists(marker):

        def fail_save(output, **_arrays):
            output.write(b"partial")
            output.flush()
            with open(marker, "x", encoding="utf-8"):
                pass
            os._exit(25)

        np.savez_compressed = fail_save


def fail_normally(_simulation: RigidSimulation) -> None:
    raise ValueError("invalid agent action")


def fail_with_large_traceback():
    raise ValueError("large worker failure " + "x" * 1_000_000)


def test_supervisor_drains_large_error_before_joining(tmp_path):
    with pytest.raises(CheckpointWorkerError, match="large worker failure"):
        run_supervised(
            fail_with_large_traceback,
            tmp_path / "unused.npz",
            target_frame=1,
            every_frames=1,
            max_restarts=0,
            worker_timeout=30,
        )


def test_session_saves_every_interval_and_resumes_absolute_target(tmp_path):
    path = tmp_path / "latest.npz"
    with CheckpointSession(build_simulation(), path, every_frames=2) as session:
        assert load_checkpoint(path).snapshot.frame == 0
        for _ in range(3):
            scripted_control(session.simulation)
            session.step()
        assert session.frame == 3
        assert load_checkpoint(path).snapshot.frame == 2

    with CheckpointSession(build_simulation(), path, every_frames=2) as session:
        assert session.restored_frame == 2
        session.run_until(6, before_frame=scripted_control)
        assert session.frame == 6
        assert load_checkpoint(path).snapshot.frame == 6
        actual = session.simulation.state.joint_q.numpy().copy()

    baseline = build_simulation()
    try:
        for _ in range(6):
            scripted_control(baseline)
            baseline.step()
        np.testing.assert_allclose(actual, baseline.state.joint_q.numpy(), atol=1e-6)
    finally:
        baseline.close()


def test_session_keeps_last_good_checkpoint_on_action_error(tmp_path):
    path = tmp_path / "latest.npz"

    def failing_control(simulation):
        if simulation.frame == 3:
            raise ValueError("bad control")
        scripted_control(simulation)

    with CheckpointSession(build_simulation(), path, every_frames=2) as session:
        with pytest.raises(ValueError, match="bad control"):
            session.run_until(8, before_frame=failing_control)
        assert session.frame == 3
    assert load_checkpoint(path).snapshot.frame == 2


def test_session_saves_final_frame_between_intervals(tmp_path):
    path = tmp_path / "latest.npz"
    with CheckpointSession(build_simulation(), path, every_frames=4) as session:
        session.run_until(3, before_frame=scripted_control)
        assert session.frame == 3
    assert load_checkpoint(path).snapshot.frame == 3


def test_session_does_not_overwrite_existing_file_when_resume_is_disabled(tmp_path):
    path = tmp_path / "latest.npz"
    with CheckpointSession(build_simulation(), path, every_frames=2):
        pass
    before = path.read_bytes()
    simulation = build_simulation()
    try:
        with pytest.raises(FileExistsError, match="already exists"):
            CheckpointSession(simulation, path, every_frames=2, resume=False)
        assert path.read_bytes() == before
    finally:
        simulation.close()


def test_supervisor_recovers_after_hard_process_exit(tmp_path):
    path = tmp_path / "latest.npz"
    result = run_supervised(
        build_simulation,
        path,
        target_frame=10,
        every_frames=2,
        before_frame=partial(crash_once, marker=str(tmp_path / "crashed")),
        max_restarts=1,
    )
    assert result.frame == 10
    assert result.restarts == 1
    assert result.restored_frame == 4
    assert load_checkpoint(path).snapshot.frame == 10

    restored = build_simulation()
    baseline = build_simulation()
    try:
        restored.load_checkpoint(path)
        for _ in range(10):
            scripted_control(baseline)
            baseline.step()
        np.testing.assert_allclose(
            restored.state.joint_q.numpy(), baseline.state.joint_q.numpy(), atol=1e-6
        )
    finally:
        restored.close()
        baseline.close()


def test_supervisor_does_not_retry_regular_python_error(tmp_path):
    path = tmp_path / "latest.npz"
    with pytest.raises(CheckpointWorkerError, match="invalid agent action"):
        run_supervised(
            build_simulation,
            path,
            target_frame=5,
            every_frames=2,
            before_frame=fail_normally,
            max_restarts=3,
        )
    assert load_checkpoint(path).snapshot.frame == 0


def test_supervisor_stops_after_restart_limit(tmp_path):
    path = tmp_path / "latest.npz"
    with pytest.raises(CheckpointWorkerCrashedError, match="latest checkpoint"):
        run_supervised(
            build_simulation,
            path,
            target_frame=5,
            every_frames=2,
            before_frame=crash_always,
            max_restarts=1,
        )
    assert load_checkpoint(path).snapshot.frame == 0


def test_supervisor_keeps_old_file_after_hard_exit_during_save(tmp_path):
    path = tmp_path / "latest.npz"
    result = run_supervised(
        build_simulation,
        path,
        target_frame=5,
        every_frames=2,
        before_frame=partial(
            crash_during_save_once, marker=str(tmp_path / "save_crashed")
        ),
        max_restarts=1,
    )
    assert result.restarts == 1
    assert result.restored_frame == 0
    assert result.frame == 5
    assert load_checkpoint(path).snapshot.frame == 5


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("solver", "use_cuda_graph"),
    [("xpbd", False), ("xpbd", True), ("rigid", False), ("rigid", True)],
)
def test_cuda_checkpoint_restores_next_frames(tmp_path, solver, use_cuda_graph):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device is unavailable")

    def make_cuda_simulation():
        return RigidSimulation(
            build_checkpoint_pendulum_scene(device="cuda:0"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver=solver,
                    dt=0.001,
                    iterations=4,
                    use_cuda_graph=use_cuda_graph,
                )
            ),
        )

    original = make_cuda_simulation()
    restored = make_cuda_simulation()
    try:
        for _ in range(5):
            scripted_control(original)
            original.step()
        path = tmp_path / "cuda.npz"
        original.save_checkpoint(path)
        restored.load_checkpoint(path)
        for _ in range(5):
            scripted_control(original)
            scripted_control(restored)
            original.step()
            restored.step()
        np.testing.assert_allclose(
            restored.state.joint_q.numpy(), original.state.joint_q.numpy(), atol=1e-5
        )
        assert restored.frame == original.frame == 10
    finally:
        original.close()
        restored.close()


@pytest.mark.parametrize("every_frames", [0, -1])
def test_session_rejects_invalid_interval(tmp_path, every_frames):
    simulation = build_simulation()
    try:
        with pytest.raises(ValueError, match="every_frames"):
            CheckpointSession(
                simulation, tmp_path / "latest.npz", every_frames=every_frames
            )
    finally:
        simulation.close()
