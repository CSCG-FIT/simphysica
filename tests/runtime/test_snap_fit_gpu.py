"""End-to-end snap-fit assembly on the GPU rigid solver.

The pull-off reference is the breakage model's analytic capacity for an
aligned 2x4 brick on a 2x4 plate: 24 friction points times ``mu * F0``
(BrickSim defaults 0.2 and 3.5 N), i.e. 16.8 N.
"""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import (
    PhysicsConfig,
    RigidSimulation,
    RigidSimulationConfig,
    register_physics_attributes,
)
from simphysica.runtime.snap_fit import (
    BrickSpec,
    ConnectionSegment,
    SnapFitBuilder,
    SnapFitSystem,
)
from simphysica.runtime.snap_fit.specs import matrix_to_pose, pose_to_matrix

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable"),
]

PLATE = BrickSpec(2, 4, 1)
BRICK = BrickSpec(2, 4)


def _physics(**overrides) -> PhysicsConfig:
    values = dict(
        solver="rigid",
        dt=0.002,
        iterations=30,
        contact_forces=True,
        broad_phase="sap",
        njmax=3000,
        nconmax=1000,
        rigid_contact_max=8000,
    )
    values.update(overrides)
    return PhysicsConfig(**values)


def _builder():
    builder = newton.ModelBuilder(gravity=-9.81)
    register_physics_attributes(builder)
    builder.add_ground_plane()
    return builder


def _step(sim, snap, frames, forces=None):
    events = []
    for _ in range(frames):
        if forces:
            wrench = np.zeros((sim.model.body_count, 6), dtype=np.float32)
            for body, force in forces.items():
                wrench[body, :3] = force
            sim.step(before_substep=lambda _: sim.state.body_f.assign(wrench))
        else:
            sim.step()
        events.extend(snap.update())
    return events


def _plate_and_loose_brick(physics=None):
    builder = _builder()
    parts = SnapFitBuilder(builder)
    plate = parts.add_brick(PLATE, (0.0, 0.0, 0.0), fixed=True)
    # Slightly misaligned and resting above the stud tips.
    brick = parts.add_brick(
        BRICK, (0.0005, 0.0003, PLATE.body_height + BRICK.system.stud_height + 0.0005)
    )
    layout = parts.finalize()
    sim = RigidSimulation(
        builder.finalize(),
        config=RigidSimulationConfig(physics=physics or _physics()),
    )
    return sim, SnapFitSystem(sim, layout), layout, plate, brick


def test_attach_requires_press_then_seats_and_pulls_off_at_capacity():
    sim, snap, layout, plate, brick = _plate_and_loose_brick()
    with closing(sim):
        body = layout.parts[brick].body
        assert _step(sim, snap, 100) == []  # its 21 mN weight is below 1 N
        height = snap.part_poses()[brick][2, 3] - PLATE.body_height
        assert height == pytest.approx(BRICK.system.stud_height, abs=2e-4)

        events = _step(sim, snap, 60, {body: (0.0, 0.0, -1.5)})
        assert [(e.kind, e.connection) for e in events] == [("attach", (plate, brick))]
        assert snap.connections[(plate, brick)] == ConnectionSegment((0, 0), 0)
        _step(sim, snap, 150)
        seated = snap.part_poses()[brick]
        assert seated[2, 3] == pytest.approx(PLATE.body_height, abs=5e-5)
        assert seated[:2, 3] == pytest.approx((0.0, 0.0), abs=5e-5)
        groups = sim.model.shape_collision_group.numpy()
        assert (
            groups[layout.parts[brick].body_shape]
            == groups[layout.parts[plate].top_shape]
        )

        broken_at = None
        for pull in np.arange(14.0, 20.0, 0.1):
            if _step(sim, snap, 5, {body: (0.0, 0.0, pull)}):
                broken_at = pull
                break
        assert broken_at is not None
        # External pull minus the brick weight reaches the clutch; the 1%
        # band covers the ramp step and the 1e-4 QP tolerances.
        assert broken_at - BRICK.mass * 9.81 == pytest.approx(16.8, rel=0.01)
        assert snap.connections == {}
        assert not any(sim.model.rigid.equality_constraint_enabled.numpy())
        groups = sim.model.shape_collision_group.numpy()
        assert (
            groups[layout.parts[brick].body_shape]
            != groups[layout.parts[plate].top_shape]
        )


def test_pull_in_waits_while_the_part_is_held_back():
    sim, snap, layout, plate, brick = _plate_and_loose_brick()
    with closing(sim):
        body = layout.parts[brick].body
        _step(sim, snap, 100)
        events = []
        while not events:
            events = _step(sim, snap, 1, {body: (0.0, 0.0, -1.5)})
        attach_height = snap.part_poses()[brick][2, 3] - PLATE.body_height
        assert attach_height > 5e-4
        # A gripper still holding the brick: the weld must not drag it home.
        _step(sim, snap, 100, {body: (0.0, 0.0, 3.0)})
        held = snap.part_poses()[brick][2, 3] - PLATE.body_height
        assert held > attach_height - 2e-4
        assert snap.connections  # the pending seat is not a structural load
        # Released: the seat completes.
        _step(sim, snap, 150)
        seated = snap.part_poses()[brick]
        assert seated[2, 3] == pytest.approx(PLATE.body_height, abs=5e-5)
        assert seated[:2, 3] == pytest.approx((0.0, 0.0), abs=5e-5)


def test_bridging_brick_closes_over_both_supports():
    builder = _builder()
    parts = SnapFitBuilder(builder)
    base = BrickSpec(8, 8, 1)
    support = BrickSpec(2, 2)
    plate = parts.add_brick(base, (0.0, 0.0, 0.0), fixed=True)
    segments = [ConnectionSegment((1, 2), 0), ConnectionSegment((1, 4), 0)]
    supports = [
        parts.add_brick(support, tuple(segment.part_transform(base, support)[:3, 3]))
        for segment in segments
    ]
    bridge_pose = segments[0].part_transform(base, support) @ ConnectionSegment(
        (0, 0), 0
    ).part_transform(support, BRICK)
    lifted = bridge_pose[:3, 3] + np.array([0.0003, 0.0002, 0.002])
    bridge = parts.add_brick(BRICK, tuple(lifted))
    layout = parts.finalize()
    sim = RigidSimulation(
        builder.finalize(), config=RigidSimulationConfig(physics=_physics())
    )
    with closing(sim):
        snap = SnapFitSystem(sim, layout)
        for support_part, segment in zip(supports, segments):
            snap.connect(plate, support_part, segment)
        _step(sim, snap, 50)
        events = _step(sim, snap, 100, {layout.parts[bridge].body: (0.0, 0.0, -3.0)})
        assert sorted(e.connection for e in events) == [(1, 3), (2, 3)]
        _step(sim, snap, 200)
        assert snap.component(bridge) == [0, 1, 2, 3]
        assert snap.part_poses()[bridge][:3, 3] == pytest.approx(
            bridge_pose[:3, 3], abs=5e-5
        )


def test_rotated_cantilever_tower_holds_under_gravity_and_peels_under_load():
    builder = _builder()
    parts = SnapFitBuilder(builder)
    base = BrickSpec(8, 8, 1)
    specs = [base, BRICK, BRICK, BrickSpec(1, 2)]
    connections = [
        (0, 1, ConnectionSegment((2, 2), 0)),
        (1, 2, ConnectionSegment((2, 2), 1)),  # rotated 90 degrees, overhanging
        (2, 3, ConnectionSegment((0, 3), 0)),  # a single stud holds the tip
    ]
    poses = {0: pose_to_matrix((0.0, 0.0, 0.0), (0, 0, 0, 1))}
    for stud, hole, segment in connections:
        poses[hole] = poses[stud] @ segment.part_transform(specs[stud], specs[hole])
    for index, spec in enumerate(specs):
        position, orientation = matrix_to_pose(poses[index])
        parts.add_brick(spec, tuple(position), tuple(orientation), fixed=index == 0)
    layout = parts.finalize()
    sim = RigidSimulation(
        builder.finalize(), config=RigidSimulationConfig(physics=_physics())
    )
    with closing(sim):
        snap = SnapFitSystem(sim, layout)
        for stud, hole, segment in connections:
            snap.connect(stud, hole, segment)
        assert _step(sim, snap, 300) == []
        for part in (1, 2, 3):
            drift = snap.part_poses()[part][:3, 3] - poses[part][:3, 3]
            assert np.linalg.norm(drift) < 2e-4
        tip = layout.parts[3].body
        broken = []
        for load in np.arange(0.5, 30.0, 0.5):
            broken = _step(sim, snap, 10, {tip: (0.0, 0.0, -load)})
            if broken:
                break
        assert broken and all(event.kind == "break" for event in broken)
        # Load at the tip peels whichever clutch the model finds overloaded;
        # the fixed base connection is the stiffest and must survive.
        assert (0, 1) in snap.connections


def test_cuda_graph_replay_sees_runtime_weld_toggles():
    physics = _physics(
        use_cuda_graph=True,
        cuda_graph_host_callbacks=True,
        cuda_graph_capture_on_init=True,
    )
    sim, snap, layout, plate, brick = _plate_and_loose_brick(physics)
    with closing(sim):
        assert sim.cuda_graph_enabled
        body = layout.parts[brick].body
        events = _step(sim, snap, 80, {body: (0.0, 0.0, -1.5)})
        assert [e.kind for e in events] == ["attach"]
        _step(sim, snap, 150)
        assert snap.part_poses()[brick][2, 3] == pytest.approx(
            PLATE.body_height, abs=5e-5
        )


def test_rejects_configurations_without_live_filters_or_forces():
    builder = _builder()
    parts = SnapFitBuilder(builder)
    parts.add_brick(PLATE, (0.0, 0.0, 0.0), fixed=True)
    parts.add_brick(BRICK, (0.0, 0.0, 0.05))
    layout = parts.finalize()
    model = builder.finalize()
    physics = _physics(contact_forces=False)
    sim = RigidSimulation(model, config=RigidSimulationConfig(physics=physics))
    with closing(sim), pytest.raises(ValueError, match="contact_forces"):
        SnapFitSystem(sim, layout)
