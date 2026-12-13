"""Persistent Newton runtime checkpoints."""

import json
import subprocess
import sys

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import (
    PhysicsConfig,
    RigidSimulation,
    RigidSimulationConfig,
    load_checkpoint,
)


def _make_sim(
    *, solver: str = "xpbd", box_width: float = 0.1, **physics
) -> RigidSimulation:
    builder = newton.ModelBuilder()
    link = builder.add_link(label="link")
    builder.add_shape_box(link, hx=box_width, hy=0.1, hz=0.25)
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
    return RigidSimulation(
        builder.finalize(device="cpu"),
        config=RigidSimulationConfig(
            physics=PhysicsConfig(solver=solver, dt=0.001, iterations=4, **physics)
        ),
    )


@pytest.mark.parametrize("solver", ["xpbd", "rigid"])
def test_checkpoint_restores_subsequent_physics_in_new_simulation(tmp_path, solver):
    original = _make_sim(solver=solver)
    restored = _make_sim(solver=solver)
    try:
        original.set_joint_targets([0], [0.6])
        for _ in range(12):
            original.step()
        path = tmp_path / "checkpoint.npz"
        original.save_checkpoint(path)
        checkpoint = load_checkpoint(path)
        assert checkpoint.snapshot.frame == 12
        assert checkpoint.snapshot.time == pytest.approx(0.012)
        restored.restore_checkpoint(checkpoint)
        assert restored.frame == original.frame
        assert restored.time == original.time

        for _ in range(8):
            original.step()
            restored.step()

        np.testing.assert_allclose(
            restored.state.joint_q.numpy(), original.state.joint_q.numpy(), atol=1e-5
        )
        np.testing.assert_allclose(
            restored.state.body_q.numpy(), original.state.body_q.numpy(), atol=1e-5
        )
        assert restored.frame == original.frame == 20
    finally:
        original.close()
        restored.close()


def test_checkpoint_rejects_same_counts_with_different_geometry(tmp_path):
    original = _make_sim()
    different = _make_sim(box_width=0.2)
    try:
        path = tmp_path / "checkpoint.npz"
        original.save_checkpoint(path)
        with pytest.raises(ValueError, match="model or physics configuration"):
            different.load_checkpoint(path)
        assert different.frame == 0
    finally:
        original.close()
        different.close()


def test_checkpoint_rejects_changed_joint_activation(tmp_path):
    original = _make_sim()
    different = _make_sim()
    try:
        path = tmp_path / "checkpoint.npz"
        original.save_checkpoint(path)
        flags = different.model.joint_enabled.numpy()
        flags[0] = 0
        different.model.joint_enabled.assign(flags)
        with pytest.raises(ValueError, match="model or physics configuration"):
            different.load_checkpoint(path)
        assert different.frame == 0
    finally:
        original.close()
        different.close()


def test_checkpoint_rejects_bad_format_before_modifying_simulation(tmp_path):
    sim = _make_sim()
    try:
        path = tmp_path / "checkpoint.npz"
        sim.save_checkpoint(path)
        with np.load(path, allow_pickle=False) as data:
            payload = {name: data[name] for name in data.files}
        payload["format_version"] = np.asarray(999, dtype=np.int64)
        np.savez(path, **payload)
        sim.step()
        with pytest.raises(ValueError, match="format version"):
            sim.load_checkpoint(path)
        assert sim.frame == 1
    finally:
        sim.close()


def test_checkpoint_rejects_nonfinite_state(tmp_path):
    sim = _make_sim()
    try:
        path = tmp_path / "checkpoint.npz"
        sim.save_checkpoint(path)
        with np.load(path, allow_pickle=False) as data:
            payload = {name: data[name] for name in data.files}
        payload["joint_q"] = np.asarray([np.nan], dtype=np.float32)
        np.savez(path, **payload)
        with pytest.raises(ValueError, match="finite"):
            load_checkpoint(path)
    finally:
        sim.close()


def test_checkpoint_snapshot_arrays_are_independent_readonly_copies():
    sim = _make_sim()
    try:
        checkpoint = sim.capture_checkpoint()
        before = checkpoint.snapshot.joint_q.copy()
        sim.set_joint_targets([0], [0.6])
        sim.step()
        np.testing.assert_array_equal(checkpoint.snapshot.joint_q, before)
        with pytest.raises(ValueError, match="read-only"):
            checkpoint.snapshot.joint_q[0] = 1.0
    finally:
        sim.close()


def test_checkpoint_loads_and_continues_in_separate_process(tmp_path):
    original = _make_sim()
    try:
        original.set_joint_targets([0], [0.6])
        for _ in range(12):
            original.step()
        path = tmp_path / "checkpoint.npz"
        original.save_checkpoint(path)
        for _ in range(8):
            original.step()
        expected = original.state.joint_q.numpy().tolist()

        code = """
import json
import runpy
import sys
make_sim = runpy.run_path(sys.argv[1])["_make_sim"]
sim = make_sim()
try:
    sim.load_checkpoint(sys.argv[2])
    for _ in range(8):
        sim.step()
    print("CHECKPOINT_RESULT=" + json.dumps({"frame": sim.frame, "joint_q": sim.state.joint_q.numpy().tolist()}))
finally:
    sim.close()
"""
        result = subprocess.run(
            [sys.executable, "-c", code, __file__, str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        line = next(
            line
            for line in result.stdout.splitlines()
            if line.startswith("CHECKPOINT_RESULT=")
        )
        actual = json.loads(line.removeprefix("CHECKPOINT_RESULT="))
        assert actual["frame"] == 20
        np.testing.assert_allclose(actual["joint_q"], expected, atol=1e-5)
    finally:
        original.close()


def test_checkpoint_save_failure_keeps_previous_file(tmp_path, monkeypatch):
    sim = _make_sim()
    try:
        path = tmp_path / "checkpoint.npz"
        sim.save_checkpoint(path)
        before = path.read_bytes()

        def fail_save(output, **arrays):
            output.write(b"partial")
            raise OSError("disk error")

        monkeypatch.setattr(np, "savez_compressed", fail_save)
        with pytest.raises(OSError, match="disk error"):
            sim.save_checkpoint(path)
        assert path.read_bytes() == before
        assert not list(tmp_path.glob(".checkpoint.npz.*.tmp"))
    finally:
        sim.close()


def test_checkpoint_supports_local_rigid_solver_on_cpu(tmp_path):
    sim = _make_sim(solver="rigid")
    try:
        sim.step(5)
        checkpoint = tmp_path / "checkpoint.npz"
        sim.save_checkpoint(checkpoint)
        assert checkpoint.is_file()
    finally:
        sim.close()
