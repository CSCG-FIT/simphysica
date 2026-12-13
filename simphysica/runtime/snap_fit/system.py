"""Snap-fit brick assembly on top of :class:`~simphysica.runtime.RigidSimulation`.

A port of BrickSim's hybrid architecture to Newton + the rigid solver:

* Bricks collide through two boxes: the brick body and a stud-height slab.
  The stud-hole geometry is never simulated as contact.
* The assembly monitor attaches a brick when its body box presses on another
  brick's stud slab with at least ``required_force`` along the stud axis while
  its pose is within the grid tolerances. The pair is then connected at the
  snapped grid pose: a rigid weld along each component's spanning tree pulls
  the part into its seat, and shapes of one component stop colliding through
  a shared negative Newton collision group.
* The breakage model redistributes the weld reactions over physical
  stud/tube clutches and face contacts and breaks the minimum cut through any
  clutch whose friction capacity is exceeded.

Welds are rigid equality rows allocated for every part pair before
``finalize`` and toggled at runtime, so the model shape never changes and a
captured CUDA graph stays valid. Poses use Newton's ``xyzw`` quaternions,
meters and a ``+z`` up axis shared by every brick of an assembly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import newton
import numpy as np
import warp as wp

from .breakage import BreakageConfig, BreakageModel, select_connections_to_break
from .specs import (
    BrickSpec,
    ConnectionSegment,
    inverse,
    matrix_to_pose,
    measure_connection,
    pose_to_matrix,
)
from .topology import BrickTopology, ConnectionKey

_BODY = 0
_TOP = 1
_SEATED_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class SnapFitConfig:
    """BrickSim's default assembly thresholds plus Newton weld settings."""

    distance_tolerance: float = 0.001
    """Largest hole-plane height above the stud tips that may attach [m]."""
    max_penetration: float = 0.005
    """Largest hole-plane depth below the stud tips that may attach [m]."""
    max_tilt: float = math.radians(5.0)
    max_yaw_error: float = math.radians(5.0)
    max_grid_error: float = 0.002
    """In-plane distance to the nearest stud grid position [m]."""
    required_force: float = 1.0
    """Compression along the stud axis needed to attach [N]."""
    breakage: BreakageConfig = field(default_factory=BreakageConfig)
    weld_solref: tuple[float, float] = (0.004, 1.0)
    """rigid ``(timeconst [s], dampratio)``; keep ``timeconst >= 2 dt``."""
    weld_solimp: tuple[float, float, float, float, float] = (
        0.99,
        0.9999,
        0.001,
        0.5,
        2.0,
    )
    """Near-hard impedance: gram-scale bricks under newton-scale loads."""
    body_friction: float = 0.5
    collision_inset: float = 1.0e-4
    """Per-side lateral clearance of the collision boxes [m]; real bricks are
    7.8 mm per 8 mm pitch. BrickSim uses full-pitch boxes."""
    stud_friction: float = 1.0
    collision_group_base: int = 1_000_000
    seat_position_tolerance: float = 3.0e-4
    """Largest weld position error [m] at which a new connection counts as seated."""
    seat_angle_tolerance: float = math.radians(1.0)
    seat_timeout: float = 1.0
    """Longest pull-in after an attach during which breakage waits [s]."""
    reattach_holdoff: float = 0.2
    """Seconds a broken pair must wait before it may attach again [s]."""
    pull_in_speed: float = 0.02
    """Rate [m/s] at which a new weld target moves from the measured pose to the seat."""
    pull_in_angular_speed: float = 0.5
    """Rate [rad/s] of the same target motion in rotation."""
    pull_in_force_limit: float = 1.0
    """Largest weld pull [N] toward the seat, per axial and in-plane direction,
    at which the target keeps advancing; a stronger pull means something (a
    gripper) holds the part back, so the seat waits instead of fighting it."""
    pull_in_torque_limit: float = 0.002
    """Same limit for the rotational part of the pull-in [N m]."""
    debug_dump_dir: str | None = None
    """Like BrickSim's ``DebugDump``: pickle every breaking solve's inputs here."""

    def __post_init__(self) -> None:
        for name in (
            "distance_tolerance",
            "max_penetration",
            "max_tilt",
            "max_yaw_error",
            "max_grid_error",
            "required_force",
            "pull_in_force_limit",
            "pull_in_torque_limit",
            "body_friction",
            "stud_friction",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.weld_solref[0] <= 0.0 or self.weld_solref[1] <= 0.0:
            raise ValueError("weld_solref entries must be positive")
        if self.collision_group_base <= 0:
            raise ValueError("collision_group_base must be positive")


@dataclass(frozen=True)
class BrickPart:
    spec: BrickSpec
    label: str
    body: int
    """Newton body index, or ``-1`` for world geometry."""
    body_shape: int
    top_shape: int
    fixed: bool = False
    """World-anchored: static geometry or a body jointed rigidly to the world."""
    fixed_pose: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.fixed and self.fixed_pose is None:
            raise ValueError("fixed parts need their world pose")
        if self.body < 0 and not self.fixed:
            raise ValueError("world geometry must be marked fixed")


@dataclass(frozen=True)
class SnapFitLayout:
    """Parts and preallocated weld rows produced by :class:`SnapFitBuilder`."""

    parts: tuple[BrickPart, ...]
    weld_rows: dict[tuple[int, int], int] = field(compare=False)
    """``(parent_part, child_part) -> equality row``; the parent is rigid body 1."""


@dataclass(frozen=True)
class SnapFitEvent:
    kind: Literal["attach", "break"]
    connection: ConnectionKey
    """``(stud_part, hole_part)``."""
    time: float
    frame: int
    utilization: dict[ConnectionKey, float] | None = field(default=None, compare=False)
    """For breaks: every clutch utilization of the component at that update."""
    internal_wrench: dict[int, list[float]] | None = field(default=None, compare=False)
    """For breaks: weld reaction per part, force [N] and torque [N m], root frame."""


class SnapFitBuilder:
    """Add snap-fit bricks to a ``newton.ModelBuilder`` before ``finalize``."""

    def __init__(
        self, builder: newton.ModelBuilder, config: SnapFitConfig = SnapFitConfig()
    ) -> None:
        self._builder = builder
        self._config = config
        self._parts: list[BrickPart] = []
        self._finalized = False

    def add_brick(
        self,
        spec: BrickSpec,
        position,
        orientation=(0.0, 0.0, 0.0, 1.0),
        *,
        fixed: bool = False,
        label: str | None = None,
        color: tuple[float, float, float] | None = None,
    ) -> int:
        """Add one brick whose bottom-centre origin is at ``position``.

        A ``fixed`` part (for example a baseplate) is static world geometry.
        Returns the part index used by connection keys.
        """

        if self._finalized:
            raise RuntimeError("snap-fit layout was already finalized")
        index = len(self._parts)
        label = label or f"brick_{index}"
        config = self._config
        group = -(config.collision_group_base + index)
        pose = pose_to_matrix(position, orientation)
        builder = self._builder

        if fixed:
            body = -1
            origin = pose
        else:
            body = builder.add_body(
                xform=wp.transform(wp.vec3(*position), wp.quat(*orientation)),
                com=wp.vec3(*spec.com),
                inertia=wp.mat33(*spec.inertia.reshape(-1)),
                mass=spec.mass,
                label=label,
                lock_inertia=True,
            )
            origin = np.eye(4)

        def shape_xform(z: float):
            local = origin @ np.array(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1]], dtype=float
            )
            local_position, local_quat = matrix_to_pose(local)
            return wp.transform(wp.vec3(*local_position), wp.quat(*local_quat))

        def shape_config(mu: float, visible: bool):
            return newton.ModelBuilder.ShapeConfig(
                density=0.0, mu=mu, collision_group=group, is_visible=visible
            )

        body_height = spec.body_height
        stud_height = spec.system.stud_height
        body_shape = builder.add_shape_box(
            body,
            xform=shape_xform(0.5 * body_height),
            hx=0.5 * spec.size_x - config.collision_inset,
            hy=0.5 * spec.size_y - config.collision_inset,
            hz=0.5 * body_height,
            cfg=shape_config(config.body_friction, True),
            color=color,
            label=f"{label}_body",
        )
        top_shape = builder.add_shape_box(
            body,
            xform=shape_xform(body_height + 0.5 * stud_height),
            hx=0.5 * spec.size_x - config.collision_inset,
            hy=0.5 * spec.size_y - config.collision_inset,
            hz=0.5 * stud_height,
            cfg=shape_config(config.stud_friction, True),
            color=color,
            label=f"{label}_studs",
        )
        self._parts.append(
            BrickPart(
                spec=spec,
                label=label,
                body=body,
                body_shape=body_shape,
                top_shape=top_shape,
                fixed=fixed,
                fixed_pose=pose if fixed else None,
            )
        )
        return index

    def register_brick(
        self,
        spec: BrickSpec,
        *,
        body: int,
        body_shape: int,
        top_shape: int,
        label: str,
        fixed_pose=None,
    ) -> int:
        """Adopt a brick whose body and two box shapes already exist.

        The body frame must be the brick's bottom-centre origin. Pass
        ``fixed_pose`` (a world ``4x4``) for a world-anchored part such as a
        baseplate welded to the world. Returns the part index.
        """

        if self._finalized:
            raise RuntimeError("snap-fit layout was already finalized")
        index = len(self._parts)
        group = -(self._config.collision_group_base + index)
        self._builder.shape_collision_group[body_shape] = group
        self._builder.shape_collision_group[top_shape] = group
        self._parts.append(
            BrickPart(
                spec=spec,
                label=label,
                body=body,
                body_shape=body_shape,
                top_shape=top_shape,
                fixed=fixed_pose is not None,
                fixed_pose=None
                if fixed_pose is None
                else np.asarray(fixed_pose, float),
            )
        )
        return index

    def finalize(self) -> SnapFitLayout:
        """Allocate one disabled weld row per part pair; call before ``finalize``."""

        if self._finalized:
            raise RuntimeError("snap-fit layout was already finalized")
        self._finalized = True
        from ...solvers.rigid_types import EqType
        from ..attributes import register_physics_attributes

        register_physics_attributes(self._builder)

        rows: dict[tuple[int, int], int] = {}
        config = self._config
        for first in range(len(self._parts)):
            for second in range(first + 1, len(self._parts)):
                a, b = self._parts[first], self._parts[second]
                if a.fixed and b.fixed:
                    continue
                parent, child = (second, first) if b.fixed else (first, second)
                indices = self._builder.add_custom_values(
                    **{
                        "rigid:equality_constraint_type": int(EqType.WELD),
                        "rigid:equality_constraint_objtype": 1,
                        "rigid:equality_constraint_body1": self._parts[parent].body,
                        "rigid:equality_constraint_body2": self._parts[child].body,
                        "rigid:equality_constraint_anchor": wp.vec3(),
                        "rigid:equality_constraint_torquescale": 1.0,
                        "rigid:equality_constraint_relpose": wp.transform_identity(),
                        "rigid:equality_constraint_joint1": -1,
                        "rigid:equality_constraint_joint2": -1,
                        "rigid:equality_constraint_polycoef": [0.0] * 5,
                        "rigid:equality_constraint_label": (
                            f"snap_{self._parts[parent].label}_{self._parts[child].label}"
                        ),
                        "rigid:equality_constraint_enabled": False,
                        "rigid:equality_constraint_world": self._builder.current_world,
                        "rigid:eq_solref": wp.vec2(*config.weld_solref),
                        "rigid:eq_solimp": config.weld_solimp,
                    }
                )
                rows[(parent, child)] = int(indices["rigid:equality_constraint_type"])
        return SnapFitLayout(parts=tuple(self._parts), weld_rows=rows)


class SnapFitSystem:
    """Runtime assembly monitor, weld scheduler and breakage checker.

    Call :meth:`update` once after every :meth:`RigidSimulation.step`. Each
    update copies contacts, body poses and (when breakage is enabled) rigid
    constraint forces to the host.
    """

    def __init__(
        self,
        simulation,
        layout: SnapFitLayout,
        config: SnapFitConfig = SnapFitConfig(),
    ) -> None:
        physics = simulation.config.physics
        if physics.solver != "rigid":
            raise ValueError("snap-fit welds require the rigid solver")
        if not physics.contact_forces:
            raise ValueError("snap-fit assembly requires contact_forces=True")
        if physics.rigid_native_contacts:
            raise ValueError("snap-fit collision groups require external contacts")
        if simulation.num_envs != 1:
            raise ValueError("snap-fit assembly currently supports one environment")
        self._sim = simulation
        self._model = simulation.model
        self._layout = layout
        self._config = config
        self._parts = layout.parts
        self._topology = BrickTopology([part.spec for part in self._parts])
        self._events: list[SnapFitEvent] = []
        self._now = float(simulation.time)
        self._broken_at: dict[ConnectionKey, float] = {}
        self._seating: dict[ConnectionKey, float] = {}
        self._row_goal: dict[int, np.ndarray] = {}
        self._row_current: dict[int, np.ndarray] = {}

        shape_count = self._model.shape_count
        self._shape_part = np.full(shape_count, -1, dtype=np.int64)
        self._shape_role = np.full(shape_count, -1, dtype=np.int64)
        for index, part in enumerate(self._parts):
            self._shape_part[part.body_shape] = index
            self._shape_role[part.body_shape] = _BODY
            self._shape_part[part.top_shape] = index
            self._shape_role[part.top_shape] = _TOP
        self._moving_parts = np.array(
            [index for index, part in enumerate(self._parts) if not part.fixed],
            dtype=np.int64,
        )
        self._moving_bodies = np.array(
            [self._parts[index].body for index in self._moving_parts], dtype=np.int32
        )

        self._row_enabled = {row: False for row in layout.weld_rows.values()}
        self._row_pair = {row: pair for pair, row in layout.weld_rows.items()}
        self._component_updated: dict[frozenset[int], float] = {}
        self._breakage_models: dict[tuple, BreakageModel] = {}
        self._weld_forces = None
        if layout.weld_rows:
            from ...solvers.rigid_welds import RigidWeldForces

            self._weld_forces = RigidWeldForces(
                simulation.backend_solver, sorted(self._row_enabled)
            )
        self._commit()

    # -- queries ------------------------------------------------------------

    @property
    def parts(self) -> tuple[BrickPart, ...]:
        return self._parts

    @property
    def topology(self) -> BrickTopology:
        return self._topology

    @property
    def connections(self) -> dict[ConnectionKey, ConnectionSegment]:
        return dict(self._topology.segments)

    @property
    def events(self) -> tuple[SnapFitEvent, ...]:
        return tuple(self._events)

    def component(self, part: int) -> list[int]:
        return self._topology.component(part)

    def part_poses(self) -> dict[int, np.ndarray]:
        """World ``4x4`` poses of every part's bottom-centre origin."""

        poses = {
            index: part.fixed_pose
            for index, part in enumerate(self._parts)
            if part.fixed
        }
        if self._moving_parts.size:
            state = self._sim.get_body_state(self._moving_bodies)
            for column, index in enumerate(self._moving_parts):
                poses[int(index)] = pose_to_matrix(
                    state.position[0, column], state.orientation[0, column]
                )
        return poses

    # -- commands -----------------------------------------------------------

    def connect(
        self, stud_part: int, hole_part: int, segment: ConnectionSegment
    ) -> None:
        """Connect two parts at a grid pose, e.g. for a prebuilt assembly.

        Like an automatic attach, the weld pulls the hole part into its seat;
        teleport it there first to avoid the transient.
        """

        self._connect((stud_part, hole_part), segment)
        self._commit()

    def disconnect(self, stud_part: int, hole_part: int) -> None:
        self._topology.disconnect((stud_part, hole_part))
        self._touch(stud_part, hole_part)
        self._commit()

    def update(self, time: float | None = None) -> list[SnapFitEvent]:
        """Run breakage, then assembly, then refresh welds and filters.

        Call it after a physics step, or from a substep hook before the next
        collision pass; pass that substep's ``time`` [s] there, because the
        runtime clock only advances once per :meth:`RigidSimulation.step`.
        """

        previous = self._now
        self._now = self._sim.time if time is None else float(time)
        new_events: list[SnapFitEvent] = []
        poses = self.part_poses()
        reactions = self._reactions()
        self._advance_pull_in(max(self._now - previous, 0.0), poses, reactions)
        if self._config.breakage.enabled:
            new_events.extend(self._check_breakage(poses, reactions))
        new_events.extend(self._check_assembly(poses))
        if new_events:
            self._commit(poses)
        self._events.extend(new_events)
        return new_events

    # -- assembly -----------------------------------------------------------

    def _check_assembly(self, poses) -> list[SnapFitEvent]:
        contacts = self._sim.get_contacts()
        if contacts.count == 0 or contacts.force is None:
            return []
        shape0, shape1 = contacts.shape0, contacts.shape1
        valid = (shape0 >= 0) & (shape1 >= 0)
        part0 = np.where(valid, self._shape_part[np.maximum(shape0, 0)], -1)
        part1 = np.where(valid, self._shape_part[np.maximum(shape1, 0)], -1)
        role0 = np.where(valid, self._shape_role[np.maximum(shape0, 0)], -1)
        role1 = np.where(valid, self._shape_role[np.maximum(shape1, 0)], -1)
        candidate = (part0 >= 0) & (part1 >= 0) & (part0 != part1) & (role0 != role1)
        forces: dict[ConnectionKey, np.ndarray] = {}
        for index in np.flatnonzero(candidate):
            # Newton reports the force that shape 1 applies on shape 0.
            force_on_shape0 = contacts.force[index, :3].astype(np.float64)
            if role0[index] == _TOP:
                key = (int(part0[index]), int(part1[index]))
                force_on_stud = force_on_shape0
            else:
                key = (int(part1[index]), int(part0[index]))
                force_on_stud = -force_on_shape0
            forces[key] = forces.get(key, np.zeros(3)) + force_on_stud

        config = self._config
        events = []
        for (stud_part, hole_part), force in sorted(forces.items()):
            if hole_part in self._topology.component_transforms(stud_part):
                continue
            # Not in BrickSim: a pair that just broke under a sustained load
            # would otherwise re-attach on the next update and chatter.
            if self._now < self._broken_at.get((stud_part, hole_part), -math.inf) + (
                config.reattach_holdoff
            ):
                continue
            stud = self._parts[stud_part].spec
            hole = self._parts[hole_part].spec
            if stud.system != hole.system:
                continue
            stud_pose, hole_pose = poses[stud_part], poses[hole_part]
            metrics = measure_connection(stud, hole, inverse(stud_pose) @ hole_pose)
            axial = float(force @ stud_pose[:3, 2])
            if not (
                -config.max_penetration <= metrics["gap"] <= config.distance_tolerance
                and metrics["tilt"] <= config.max_tilt
                and metrics["yaw_error"] <= config.max_yaw_error
                and metrics["grid_error"] <= config.max_grid_error
                and axial <= -config.required_force
            ):
                continue
            segment = metrics["segment"]
            if not segment.overlap(stud, hole).valid:
                continue
            for key in self._connect((stud_part, hole_part), segment):
                self._seating[key] = self._now
                events.append(self._event("attach", key))
        return events

    def _connect(
        self, key: ConnectionKey, segment: ConnectionSegment
    ) -> list[ConnectionKey]:
        """Connect and close over every other seated stud/hole pair."""

        stud_part, hole_part = key
        first = self._topology.component_transforms(stud_part)
        second = self._topology.component_transforms(hole_part)
        if hole_part in first:
            self._topology.connect(key, segment)
            return [key]
        stud_to_hole = segment.part_transform(
            self._parts[stud_part].spec, self._parts[hole_part].spec
        )
        merged = dict(first)
        for part, pose in second.items():
            merged[part] = stud_to_hole @ pose
        added = []
        for a in first:
            for b in second:
                for stud_index, hole_index in ((a, b), (b, a)):
                    candidate = self._seated_segment(stud_index, hole_index, merged)
                    if candidate is not None:
                        self._topology.connect((stud_index, hole_index), candidate)
                        added.append((stud_index, hole_index))
        if key not in added:
            self._topology.connect(key, segment)
            added.append(key)
        self._touch(stud_part, hole_part)
        return added

    def _seated_segment(self, stud_index, hole_index, transforms):
        stud = self._parts[stud_index].spec
        hole = self._parts[hole_index].spec
        if stud.system != hole.system:
            return None
        relative = inverse(transforms[stud_index]) @ transforms[hole_index]
        metrics = measure_connection(stud, hole, relative)
        seated = (
            abs(metrics["gap"] + stud.system.stud_height) < _SEATED_TOLERANCE
            and metrics["tilt"] < _SEATED_TOLERANCE
            and metrics["yaw_error"] < _SEATED_TOLERANCE
            and metrics["grid_error"] < _SEATED_TOLERANCE
        )
        if not seated:
            return None
        segment = metrics["segment"]
        return segment if segment.overlap(stud, hole).valid else None

    # -- breakage -----------------------------------------------------------

    def _reactions(self):
        """Weld reactions of the last substep, when pull-in or breakage needs them."""

        if self._weld_forces is None or not (
            self._row_goal
            or (self._config.breakage.enabled and self._topology.segments)
        ):
            return {}
        return self._weld_forces.read()

    def _check_breakage(self, poses, reactions) -> list[SnapFitEvent]:
        if self._weld_forces is None or not self._topology.segments:
            return []
        events = []
        now = self._now
        for members in self._topology.components():
            if len(members) < 2:
                continue
            members_key = frozenset(members)
            updated = self._component_updated.get(members_key, -math.inf)
            if now < updated + self._config.breakage.cooldown:
                continue
            root = self._root(members)
            clutches = sorted(self._topology.connections_between(members, members))
            # Not in BrickSim, whose PhysX weld seats a part within one step:
            # a soft rigid weld pulls a new part in over several substeps
            # (longer if a gripper holds it back), and those seating reactions
            # are not structural loads. Wait until the component has seated
            # once (or the timeout passes); later stretch under load counts.
            pending = [key for key in clutches if key in self._seating]
            if pending:
                if self._seated(root, poses) or all(
                    now > self._seating[key] + self._config.seat_timeout
                    for key in pending
                ):
                    for key in pending:
                        del self._seating[key]
                else:
                    continue
            cache_key = (members_key, tuple(clutches))
            model = self._breakage_models.get(cache_key)
            if model is None:
                transforms = self._topology.component_transforms(root)
                fixed = frozenset(p for p in members if self._parts[p].fixed)
                model = BreakageModel(
                    [part.spec for part in self._parts],
                    transforms,
                    [(key, self._topology.segments[key]) for key in clutches],
                    fixed=fixed,
                    config=self._config.breakage,
                )
                self._breakage_models[cache_key] = model
            wrench = self._internal_wrenches(model.members, reactions, poses, root)
            solution = model.solve(wrench)
            if not solution.converged:
                continue
            broken = select_connections_to_break(model.clutches, solution.utilization)
            if broken and self._config.debug_dump_dir:
                self._dump_breakage(model, clutches, root, wrench, solution, broken)
            for key in broken:
                self._broken_at[key] = now
                self._topology.disconnect(key)
                self._touch(*key)
                event = self._event("break", key)
                events.append(
                    SnapFitEvent(
                        kind=event.kind,
                        connection=event.connection,
                        time=event.time,
                        frame=event.frame,
                        utilization={
                            clutch: float(value)
                            for clutch, value in zip(
                                model.clutches, solution.utilization
                            )
                        },
                        internal_wrench={
                            part: [float(v) for v in row]
                            for part, row in zip(model.members, wrench)
                        },
                    )
                )
        return events

    def _dump_breakage(self, model, clutches, root, wrench, solution, broken):
        import os
        import pickle

        os.makedirs(self._config.debug_dump_dir, exist_ok=True)
        path = os.path.join(
            self._config.debug_dump_dir,
            f"breakage_{self._sim.frame:08d}_{len(self._events):04d}.pkl",
        )
        with open(path, "wb") as stream:
            pickle.dump(
                {
                    "time": self._now,
                    "labels": [part.label for part in self._parts],
                    "specs": [part.spec for part in self._parts],
                    "transforms": self._topology.component_transforms(root),
                    "clutches": [
                        (key, self._topology.segments[key]) for key in clutches
                    ],
                    "fixed": [p for p in model.members if self._parts[p].fixed],
                    "members": model.members,
                    "wrench": wrench,
                    "utilization": solution.utilization,
                    "slack_fraction": solution.slack_fraction,
                    "broken": broken,
                    "config": self._config.breakage,
                },
                stream,
            )

    def _seated(self, root: int, poses) -> bool:
        transforms = self._topology.component_transforms(root)
        config = self._config
        for parent, child in self._topology.spanning_tree(root):
            expected = inverse(transforms[parent]) @ transforms[child]
            actual = inverse(poses[parent]) @ poses[child]
            error = inverse(expected) @ actual
            angle = math.acos(
                max(-1.0, min(1.0, (np.trace(error[:3, :3]) - 1.0) / 2.0))
            )
            if (
                np.linalg.norm(error[:3, 3]) > config.seat_position_tolerance
                or angle > config.seat_angle_tolerance
            ):
                return False
        return True

    def _internal_wrenches(self, members, reactions, poses, root) -> np.ndarray:
        """Weld reactions per part: force and torque about its COM, root frame."""

        index = {part: row for row, part in enumerate(members)}
        world = np.zeros((len(members), 6))
        coms = {
            part: poses[part][:3, :3] @ self._parts[part].spec.com + poses[part][:3, 3]
            for part in members
        }
        for row, (force2, torque2_local) in reactions.items():
            parent, child = self._row_pair[row]
            if not self._row_enabled[row] or child not in index:
                continue
            child_pose = poses[child]
            torque2 = child_pose[:3, :3] @ torque2_local
            anchor = child_pose[:3, 3]
            for part, sign in ((child, 1.0), (parent, -1.0)):
                if part not in index:
                    continue
                force = sign * force2
                torque = sign * torque2 + np.cross(anchor - coms[part], force)
                world[index[part], :3] += force
                world[index[part], 3:] += torque
        rotation = poses[root][:3, :3]
        return np.hstack([world[:, :3] @ rotation, world[:, 3:] @ rotation])

    # -- welds and filtering -------------------------------------------------

    def _root(self, members: Sequence[int]) -> int:
        fixed = [part for part in members if self._parts[part].fixed]
        return min(fixed) if fixed else min(members)

    def _touch(self, *parts: int) -> None:
        now = self._now
        for part in parts:
            self._component_updated[frozenset(self._topology.component(part))] = now

    def _measured_target(self, row: int, poses) -> np.ndarray:
        parent, child = self._row_pair[row]
        if self._parts[parent].body < 0:
            return poses[child]
        return inverse(poses[parent]) @ poses[child]

    def _advance_pull_in(self, dt: float, poses, reactions) -> None:
        """Move each new weld target toward its seat at a bounded rate and pull.

        Not in BrickSim, whose hard PhysX weld seats a part at once. A soft
        rigid weld aimed straight at the seat yanks a still-held brick
        through the jaws; that tug is a load the real clutch never sees,
        because a real brick is seated by the press itself. So the target
        moves at a bounded speed, and its axial, in-plane and rotational
        parts each pause while the weld already pulls the part toward the
        seat harder than ``pull_in_force_limit`` / ``pull_in_torque_limit``
        (a gripper holds it back). A press, which the weld resists, and a
        released part both let it seat.
        """

        if dt <= 0.0:
            return
        config = self._config
        changed = False
        for row, goal in self._row_goal.items():
            current = self._row_current[row]
            if np.array_equal(current, goal):
                continue
            parent, child = self._row_pair[row]
            # Target frame: the parent body, or the world for a world-body parent.
            if self._parts[parent].body < 0:
                frame = np.eye(3)
                axis = self._parts[parent].fixed_pose[:3, 2]
            else:
                frame = poses[parent][:3, :3]
                axis = np.array([0.0, 0.0, 1.0])
            force = np.zeros(3)
            torque = np.zeros(3)
            if row in reactions:
                force_world, torque_child = reactions[row]
                force = frame.T @ force_world
                torque = frame.T @ (poses[child][:3, :3] @ torque_child)

            step = current.copy()
            offset = goal[:3, 3] - current[:3, 3]
            axial = (offset @ axis) * axis
            for part in (axial, offset - axial):
                distance = float(np.linalg.norm(part))
                if distance < 1e-9:
                    step[:3, 3] += part
                    continue
                direction = part / distance
                if force @ direction <= config.pull_in_force_limit:
                    step[:3, 3] += direction * min(distance, config.pull_in_speed * dt)
            turn = goal[:3, :3] @ current[:3, :3].T
            angle = math.acos(max(-1.0, min(1.0, (np.trace(turn) - 1.0) / 2.0)))
            if angle < 1e-6:
                step[:3, :3] = goal[:3, :3]
            elif torque @ _rotation_axis(turn) <= config.pull_in_torque_limit:
                fraction = min(1.0, config.pull_in_angular_speed * dt / angle)
                step[:3, :3] = _rotation_power(turn, fraction) @ current[:3, :3]
            if np.allclose(step, goal, rtol=0.0, atol=1e-9):
                step = goal.copy()
            if not np.array_equal(step, current):
                self._row_current[row] = step
                changed = True
        if changed:
            self._write_relposes()

    def _write_relposes(self) -> None:
        model = self._model
        relpose = model.rigid.equality_constraint_relpose.numpy()
        for row, current in self._row_current.items():
            position, quat = matrix_to_pose(current)
            relpose[row] = np.concatenate([position, quat]).astype(relpose.dtype.type)
        model.rigid.equality_constraint_relpose.assign(relpose)
        self._sim.notify_newton_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)

    def _commit(self, poses=None) -> None:
        """Enable spanning-tree welds at snapped poses and share collision groups.

        With measured ``poses``, a newly enabled weld starts at the parts'
        current relative pose and :meth:`_advance_pull_in` seats it.
        """

        model = self._model
        relpose = model.rigid.equality_constraint_relpose.numpy()
        enabled = model.rigid.equality_constraint_enabled.numpy()
        groups = model.shape_collision_group.numpy()
        wanted: dict[int, np.ndarray] = {}
        for members in self._topology.components():
            root = self._root(members)
            group = -(self._config.collision_group_base + root)
            for part in members:
                groups[self._parts[part].body_shape] = group
                groups[self._parts[part].top_shape] = group
            transforms = self._topology.component_transforms(root)
            for a, b in self._topology.spanning_tree(root):
                # Rows are oriented at build time (fixed or lower index first).
                parent, child = (a, b) if (a, b) in self._layout.weld_rows else (b, a)
                row = self._layout.weld_rows.get((parent, child))
                if row is None:
                    continue  # both parts are fixed
                target = inverse(transforms[parent]) @ transforms[child]
                if self._parts[parent].body < 0:
                    # rigid world body: the relative pose is a world pose.
                    target = self._parts[parent].fixed_pose @ target
                wanted[row] = target

        changed = False
        for row in self._row_enabled:
            active = row in wanted
            if active:
                goal = wanted[row]
                previous_goal = self._row_goal.get(row)
                if (
                    not self._row_enabled[row]
                    or previous_goal is None
                    or not np.allclose(previous_goal, goal)
                ):
                    self._row_goal[row] = goal
                    self._row_current[row] = (
                        goal.copy()
                        if poses is None
                        else self._measured_target(row, poses)
                    )
                position, quat = matrix_to_pose(self._row_current[row])
                pose = np.concatenate([position, quat]).astype(relpose.dtype.type)
                if not np.allclose(relpose[row], pose):
                    relpose[row] = pose
                    changed = True
            else:
                self._row_goal.pop(row, None)
                self._row_current.pop(row, None)
            if bool(enabled[row]) != active:
                enabled[row] = active
                changed = True
            self._row_enabled[row] = active
        if changed:
            model.rigid.equality_constraint_relpose.assign(relpose)
            model.rigid.equality_constraint_enabled.assign(enabled)
            self._sim.notify_newton_model_changed(
                newton.ModelFlags.CONSTRAINT_PROPERTIES
            )
        model.shape_collision_group.assign(groups)

    def _event(self, kind, key) -> SnapFitEvent:
        return SnapFitEvent(
            kind=kind, connection=key, time=self._now, frame=self._sim.frame
        )


def _rotation_axis(rotation: np.ndarray) -> np.ndarray:
    """Unit axis of a rotation matrix with a non-zero angle."""

    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        # Half-turn: the symmetric part carries the axis.
        return np.sqrt(np.maximum((np.diag(rotation) + 1.0) / 2.0, 0.0))
    return axis / norm


def _rotation_power(rotation: np.ndarray, fraction: float) -> np.ndarray:
    """``rotation ** fraction`` through its axis-angle form."""

    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.eye(3)
    axis = _rotation_axis(rotation)
    theta = angle * fraction
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + math.sin(theta) * k + (1 - math.cos(theta)) * (k @ k)


def seated_pose(
    stud_pose: np.ndarray,
    stud: BrickSpec,
    hole: BrickSpec,
    segment: ConnectionSegment,
) -> tuple[np.ndarray, np.ndarray]:
    """World ``(position, xyzw)`` of a hole part seated on ``stud_pose``."""

    return matrix_to_pose(stud_pose @ segment.part_transform(stud, hole))


__all__ = [
    "BrickPart",
    "SnapFitBuilder",
    "SnapFitConfig",
    "SnapFitEvent",
    "SnapFitLayout",
    "SnapFitSystem",
    "seated_pose",
]
