# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics of Newton articulations, writing body poses and COM twists.

The chain plan covers one grounded fixed/revolute/prismatic articulation. The
articulation plan covers every articulation of a model with fixed, revolute,
prismatic, free and D6 (translations plus at most one rotation) joints; other
joint types make prepare_articulation_fk return None.

Articulation frame conventions matching Newton Model I/O.
(Copyright 2025 The Newton Developers, Apache-2.0). No Newton numerical calls.
"""

import numpy as np
import warp as wp
from newton import BodyFlags, JointType

_ALL_BODIES = wp.constant(int(BodyFlags.ALL))


@wp.func
def _joint_motion(
    kind: int,
    axes: wp.array[wp.vec3],
    q: wp.array[float],
    qd: wp.array[float],
    qs: int,
    ds: int,
    linear_axes: int,
    angular_axes: int,
):
    """Joint transform and its twist in the parent anchor frame (linear, angular)."""
    motion = wp.transform_identity()
    linear = wp.vec3()
    angular = wp.vec3()
    if kind == JointType.PRISMATIC:
        axis = axes[ds]
        motion = wp.transform(axis * q[qs], wp.quat_identity())
        linear = axis * qd[ds]
    elif kind == JointType.REVOLUTE:
        axis = axes[ds]
        motion = wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, q[qs]))
        angular = axis * qd[ds]
    elif kind == JointType.FREE:
        motion = wp.transform(
            wp.vec3(q[qs], q[qs + 1], q[qs + 2]),
            wp.quat(q[qs + 3], q[qs + 4], q[qs + 5], q[qs + 6]),
        )
        # Linear rates are the child COM velocity, both in the parent frame.
        linear = wp.vec3(qd[ds], qd[ds + 1], qd[ds + 2])
        angular = wp.vec3(qd[ds + 3], qd[ds + 4], qd[ds + 5])
    elif kind == JointType.D6:
        # Translations first, then at most one rotation (checked on the host).
        offset = wp.vec3()
        for i in range(linear_axes):
            axis = axes[ds + i]
            offset += axis * q[qs + i]
            linear += axis * qd[ds + i]
        spin = wp.quat_identity()
        if angular_axes == 1:
            axis = axes[ds + linear_axes]
            spin = wp.quat_from_axis_angle(axis, q[qs + linear_axes])
            angular = qd[ds + linear_axes] * axis
        motion = wp.transform(offset, spin)
    return motion, linear, angular


@wp.func
def _place_child(
    kind: int,
    parent: int,
    child: int,
    parent_anchor: wp.transform,
    child_anchor: wp.transform,
    motion: wp.transform,
    linear: wp.vec3,
    angular: wp.vec3,
    com: wp.array[wp.vec3],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
):
    """Return the child body pose and world COM twist (linear, angular)."""
    anchor = parent_anchor
    if parent >= 0:
        anchor = pose[parent] * anchor
    pivot = anchor * motion
    child_pose = pivot * wp.transform_inverse(child_anchor)
    x = wp.transform_get_translation(child_pose)
    # Parent motion is sampled at the current child origin.
    carried = wp.vec3()
    omega = wp.vec3()
    if parent >= 0:
        omega = wp.spatial_bottom(twist[parent])
        arm = x - wp.transform_point(pose[parent], com[parent])
        carried = wp.spatial_top(twist[parent]) + wp.cross(omega, arm)
    slide = wp.transform_vector(anchor, linear)
    spin = wp.transform_vector(anchor, angular)
    lever = wp.transform_vector(child_pose, com[child])
    if kind == JointType.FREE:
        # Shift the relative child COM velocity back to the child origin.
        slide = slide - wp.cross(spin, lever)
    else:
        # Joint rates act at the child anchor; transport them to the origin.
        slide = slide + wp.cross(spin, x - wp.transform_get_translation(pivot))
    velocity = carried + slide
    omega = omega + spin
    return child_pose, wp.spatial_vector(velocity + wp.cross(omega, lever), omega)


@wp.kernel
def _forward(
    kinds: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    parent_anchor: wp.array[wp.transform],
    child_anchor: wp.array[wp.transform],
    axes: wp.array[wp.vec3],
    coords: wp.array[int],
    dofs: wp.array[int],
    com: wp.array[wp.vec3],
    q: wp.array[float],
    qd: wp.array[float],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
):
    for j in range(kinds.shape[0]):
        motion, linear, angular = _joint_motion(
            kinds[j], axes, q, qd, coords[j], dofs[j], 0, 0
        )
        c = children[j]
        child_pose, child_twist = _place_child(
            kinds[j],
            parents[j],
            c,
            parent_anchor[j],
            child_anchor[j],
            motion,
            linear,
            angular,
            com,
            pose,
            twist,
        )
        pose[c] = child_pose
        twist[c] = child_twist


@wp.kernel(enable_backward=False)
def _articulation_forward(
    starts: wp.array[int],
    ends: wp.array[int],
    joint_articulation: wp.array[int],
    kinds: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    parent_anchor: wp.array[wp.transform],
    child_anchor: wp.array[wp.transform],
    axes: wp.array[wp.vec3],
    coords: wp.array[int],
    dofs: wp.array[int],
    dof_dim: wp.array2d[int],
    com: wp.array[wp.vec3],
    body_flags: wp.array[wp.int32],
    q: wp.array[float],
    qd: wp.array[float],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
):
    # One thread per articulation, joints in topological (index) order.
    a = wp.tid()
    for j in range(starts[a], ends[a]):
        if joint_articulation[j] == -1:
            continue
        motion, linear, angular = _joint_motion(
            kinds[j], axes, q, qd, coords[j], dofs[j], dof_dim[j, 0], dof_dim[j, 1]
        )
        c = children[j]
        child_pose, child_twist = _place_child(
            kinds[j],
            parents[j],
            c,
            parent_anchor[j],
            child_anchor[j],
            motion,
            linear,
            angular,
            com,
            pose,
            twist,
        )
        # Newton's default filter: every dynamic, kinematic or proxy body.
        if (body_flags[c] & _ALL_BODIES) != 0:
            pose[c] = child_pose
            twist[c] = child_twist


def _check_array(value, dtype, length, device, name):
    if (
        not isinstance(value, wp.array)
        or value.dtype != dtype
        or value.shape != (length,)
        or value.device != device
    ):
        raise ValueError(
            f"{name} requires a {dtype} array of length {length} on {device}"
        )


class _ChainPlan:
    def __init__(self, model):
        self.model = model

    def eval(self, joint_q, joint_qd, state) -> None:
        """Update only articulated body poses and world COM twists, in place."""
        m = self.model
        _check_array(joint_q, wp.float32, m.joint_coord_count, m.device, "joint_q")
        _check_array(joint_qd, wp.float32, m.joint_dof_count, m.device, "joint_qd")
        _check_array(state.body_q, wp.transform, m.body_count, m.device, "body_q")
        _check_array(
            state.body_qd, wp.spatial_vector, m.body_count, m.device, "body_qd"
        )
        wp.launch(
            _forward,
            dim=1,
            inputs=[
                m.joint_type,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                m.joint_axis,
                m.joint_q_start,
                m.joint_qd_start,
                m.body_com,
                joint_q,
                joint_qd,
            ],
            outputs=[state.body_q, state.body_qd],
            device=m.device,
        )


def prepare_chain_fk(model):
    """Validate one finalized grounded tree, before any state mutation.

    Reads topology on the host (synchronizes for CUDA). Reuse the returned
    plan only while topology and indexing remain unchanged. Its eval method
    reads live joint frames, axes and COM values, without host synchronization.
    Non-articulated bodies are left untouched. No body masks are supported.
    """
    n = model.joint_count
    if (
        not n
        or model.articulation_count != 1
        or list(model.articulation_start.numpy()) != [0, n]
        or list(model.articulation_end.numpy()) != [n]
    ):
        raise ValueError("FK requires one nonempty grounded articulation")
    if np.any(model.joint_articulation.numpy() != 0):
        raise ValueError("All joints must belong to the grounded articulation")
    widths = {
        JointType.FIXED: (0, 0),
        JointType.REVOLUTE: (0, 1),
        JointType.PRISMATIC: (1, 0),
    }
    seen = set()
    offset = 0
    qstarts, vstarts = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    if qstarts.shape != (n + 1,) or vstarts.shape != (n + 1,):
        raise ValueError("Invalid joint coordinate offsets")
    for j, (kind, p, c, dims) in enumerate(
        zip(
            model.joint_type.numpy(),
            model.joint_parent.numpy(),
            model.joint_child.numpy(),
            model.joint_dof_dim.numpy(),
            strict=True,
        )
    ):
        if kind not in widths:
            raise ValueError(f"Unsupported joint type {kind} at joint {j}")
        if (
            (p != -1 if j == 0 else p not in seen)
            or c in seen
            or not 0 <= c < model.body_count
        ):
            raise ValueError(f"Invalid grounded articulation topology at joint {j}")
        if tuple(dims) != widths[kind] or qstarts[j] != offset or vstarts[j] != offset:
            raise ValueError(f"Invalid joint coordinate layout at joint {j}")
        seen.add(c)
        offset += sum(widths[kind])
    if any(
        count != offset
        for count in (
            model.joint_coord_count,
            model.joint_dof_count,
            qstarts[-1],
            vstarts[-1],
            len(model.joint_axis),
        )
    ):
        raise ValueError("Inconsistent joint coordinate or axis count")
    return _ChainPlan(model)


class _ArticulationPlan:
    def __init__(self, model):
        self.model = model

    def eval(self, joint_q, joint_qd, state) -> None:
        """Newton eval_fk with no mask: update articulated body poses and twists."""
        m = self.model
        _check_array(joint_q, wp.float32, m.joint_coord_count, m.device, "joint_q")
        _check_array(joint_qd, wp.float32, m.joint_dof_count, m.device, "joint_qd")
        if not m.articulation_count:
            return
        wp.launch(
            _articulation_forward,
            dim=m.articulation_count,
            inputs=[
                m.articulation_start,
                m.articulation_end,
                m.joint_articulation,
                m.joint_type,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                m.joint_axis,
                m.joint_q_start,
                m.joint_qd_start,
                m.joint_dof_dim,
                m.body_com,
                m.body_flags,
                joint_q,
                joint_qd,
            ],
            outputs=[state.body_q, state.body_qd],
            device=m.device,
        )


def prepare_articulation_fk(model):
    """Return a reusable FK plan, or None when a joint type is not supported.

    Reads joint types on the host (synchronizes for CUDA); call it outside graph
    capture. Joints outside any articulation are ignored, as in Newton.
    """
    if model.joint_count == 0:
        return _ArticulationPlan(model)
    kinds = model.joint_type.numpy()
    dims = model.joint_dof_dim.numpy()
    used = model.joint_articulation.numpy() >= 0
    simple = np.isin(
        kinds,
        [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC, JointType.FREE],
    )
    d6 = (kinds == JointType.D6) & (dims[:, 1] <= 1)
    if not np.all(simple[used] | d6[used]):
        return None
    return _ArticulationPlan(model)


@wp.kernel
def _point_jacobian(
    column_joint: wp.array[int],
    kinds: wp.array[int],
    parents: wp.array[int],
    parent_anchor: wp.array[wp.transform],
    axes: wp.array[wp.vec3],
    pose: wp.array[wp.transform],
    target: int,
    point: wp.vec3,
    origin_form: bool,
    jacobian: wp.array2d[float],
):
    col = wp.tid()
    j = column_joint[col]
    linear, angular = wp.vec3(), wp.vec3()
    if j >= 0:
        anchor = parent_anchor[j]
        parent = parents[j]
        if parent >= 0:
            anchor = pose[parent] * anchor
        axis = wp.transform_vector(anchor, axes[col])
        if kinds[j] == JointType.REVOLUTE:
            lever = wp.transform_point(
                pose[target], point
            ) - wp.transform_get_translation(anchor)
            angular = axis
            linear = wp.cross(axis, lever)
            if origin_form:
                linear = wp.cross(
                    wp.transform_get_translation(anchor), axis
                ) + wp.cross(axis, wp.transform_point(pose[target], point))
        else:
            linear = axis
    for row in range(3):
        jacobian[row, col] = linear[row]
        jacobian[3 + row, col] = angular[row]


class _PointJacobianPlan:
    def __init__(self, model, body, point, columns):
        self.model = model
        self.body = body
        self.point = point
        self.columns = columns

    def eval(self, state, out) -> None:
        """Write the world point Jacobian from current FK poses (no device allocation or readback)."""
        self._eval(state, out, False)

    def _eval(self, state, out, origin_form):
        m = self.model
        _check_array(state.body_q, wp.transform, m.body_count, m.device, "body_q")
        if (
            not isinstance(out, wp.array)
            or out.dtype != wp.float32
            or out.shape != (6, m.joint_dof_count)
            or out.device != m.device
            or not out.is_contiguous
        ):
            raise ValueError(
                f"out requires a contiguous float32 (6, {m.joint_dof_count}) array on {m.device}"
            )
        if m.joint_dof_count:
            wp.launch(
                _point_jacobian,
                dim=m.joint_dof_count,
                device=m.device,
                inputs=[
                    self.columns,
                    m.joint_type,
                    m.joint_parent,
                    m.joint_X_p,
                    m.joint_axis,
                    state.body_q,
                    self.body,
                    self.point,
                    origin_form,
                ],
                outputs=[out],
            )


def prepare_point_jacobian(model, body_index, local_point):
    """Prepare a geometric Jacobian for an articulated body's local point (metres).

    Preparation validates/synchronizes topology on the host. Reuse while topology
    is unchanged; run FK first for each new configuration. plan.eval(state, out)
    overwrites a caller-owned (6, joint_dof_count) device float32 buffer with world
    linear then angular rows. Multiplication by joint_qd yields point velocity in
    m/s and body angular velocity in rad/s. The point is relative to the body
    frame origin, not its center of mass. Non-ancestor columns are exactly zero.
    """
    prepare_chain_fk(model)
    if isinstance(body_index, (bool, np.bool_)) or not isinstance(
        body_index, (int, np.integer)
    ):
        raise ValueError("body_index must be an articulated body index")
    point = np.asarray(local_point, dtype=np.float32)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("local_point requires three finite float32 coordinates")
    incoming = {int(body): j for j, body in enumerate(model.joint_child.numpy())}
    if body_index not in incoming:
        raise ValueError("body_index must identify a body in the articulation")
    parents = model.joint_parent.numpy()
    starts = model.joint_qd_start.numpy()
    columns = np.full(model.joint_dof_count, -1, dtype=np.int32)
    ancestor = int(body_index)
    while ancestor >= 0:
        j = incoming[ancestor]
        columns[starts[j] : starts[j + 1]] = j
        ancestor = int(parents[j])
    return _PointJacobianPlan(
        model,
        int(body_index),
        wp.vec3(*point),
        wp.array(columns, dtype=int, device=model.device),
    )


@wp.kernel
def _relative_joint_poses(
    kinds: wp.array[int],
    axes: wp.array[wp.vec3],
    starts: wp.array[int],
    q: wp.array[float],
    parent_frame: wp.array[wp.transform],
    child_frame: wp.array[wp.transform],
    relative: wp.array[wp.transform],
):
    j = wp.tid()
    motion = wp.transform_identity()
    if kinds[j] == JointType.PRISMATIC:
        motion = wp.transform(axes[starts[j]] * q[starts[j]], wp.quat_identity())
    elif kinds[j] == JointType.REVOLUTE:
        motion = wp.transform(
            wp.vec3(), wp.quat_from_axis_angle(axes[starts[j]], q[starts[j]])
        )
    relative[j] = parent_frame[j] * motion * wp.transform_inverse(child_frame[j])


@wp.kernel
def _ik_world_poses(
    parent_joint: wp.array[int],
    children: wp.array[int],
    relative: wp.array[wp.transform],
    pose: wp.array[wp.transform],
):
    # Newton's analytic IK uses a tip-to-root product of local transforms.
    # It is mathematically the same FK, but changing the association affects
    # iterative trust-region decisions in ill-conditioned float32 problems.
    j = wp.tid()
    value = relative[j]
    ancestor = parent_joint[j]
    while ancestor >= 0:
        value = relative[ancestor] * value
        ancestor = parent_joint[ancestor]
    pose[children[j]] = value
