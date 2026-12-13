# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the rigid solver forward velocity stage of a tendon-free model.

Actuator velocities, then world-axis body twists and joint-axis rates at each
root subtree's COM (smooth.com_vel), passive forces and bias forces. The
position stage supplies cdof in angular-first spatial-vector order and the
world-specific actuator moment rows. Tendon velocities and bias terms are not
implemented (validated by rigid_step). See LICENSE.MuJoCo-Warp for the
compatibility reference.
"""

import warp as wp

from .passive_joint import passive
from .rigid_bias import rne
from .rigid_types import JointType


@wp.func
def _axis_rate(twist: wp.spatial_vector, axis: wp.spatial_vector):
    omega = wp.spatial_top(twist)
    angular_axis = wp.spatial_top(axis)
    return wp.spatial_vector(
        wp.cross(omega, angular_axis),
        wp.cross(omega, wp.spatial_bottom(axis))
        + wp.cross(wp.spatial_bottom(twist), angular_axis),
    )


@wp.kernel(enable_backward=False)
def _body_twists(
    bodies: wp.array[int],
    parents: wp.array[int],
    joint_start: wp.array[int],
    joint_count: wp.array[int],
    dof_start: wp.array[int],
    kinds: wp.array[int],
    axes: wp.array2d[wp.spatial_vector],
    speeds: wp.array2d[float],
    twists: wp.array2d[wp.spatial_vector],
    rates: wp.array2d[wp.spatial_vector],
):
    world, slot = wp.tid()
    body = bodies[slot]
    if body == 0:
        twists[world, body] = wp.spatial_vector()
        return
    twist = twists[world, parents[body]]
    for joint in range(joint_start[body], joint_start[body] + joint_count[body]):
        first = dof_start[joint]
        kind = kinds[joint]
        if kind == JointType.FREE:
            # A free joint translates along fixed world axes before rotating.
            for k in range(3):
                rates[world, first + k] = wp.spatial_vector()
                twist += axes[world, first + k] * speeds[world, first + k]
        start = first + wp.where(kind == JointType.FREE, 3, 0)
        width = wp.where(kind == JointType.FREE or kind == JointType.BALL, 3, 1)
        # All three ball axes use the same incoming twist. Sequential joints
        # on one body each see the contributions from the preceding joint.
        incoming = twist
        for k in range(width):
            dof = start + k
            axis = axes[world, dof]
            rates[world, dof] = _axis_rate(incoming, axis)
            twist += axis * speeds[world, dof]
    twists[world, body] = twist


def com_vel(model, data):
    """Publish body twists and axis rates in place, parents before children."""
    for bodies in model.body_tree:
        wp.launch(
            _body_twists,
            (data.nworld, bodies.size),
            inputs=[
                bodies,
                model.body_parentid,
                model.body_jntadr,
                model.body_jntnum,
                model.jnt_dofadr,
                model.jnt_type,
                data.cdof,
                data.qvel,
            ],
            outputs=[data.cvel, data.cdof_dot],
            device=data.qvel.device,
        )


@wp.kernel(enable_backward=False)
def _actuator_speeds(
    speeds: wp.array2d[float],
    offsets: wp.array2d[int],
    widths: wp.array2d[int],
    columns: wp.array2d[int],
    moment: wp.array2d[float],
    out: wp.array2d[float],
):
    world, actuator = wp.tid()
    start = offsets[world, actuator]
    value = float(0.0)
    for k in range(start, start + widths[world, actuator]):
        value += moment[world, k] * speeds[world, columns[world, k]]
    out[world, actuator] = value


def fwd_velocity(m, d):
    """Run the admitted IMPLICITFAST velocity stage of a tendon-free model.

    Without tendons there are no tendon velocities or armature bias forces.
    """
    device = d.qvel.device
    if m.nactuator:
        wp.launch(
            _actuator_speeds,
            dim=(d.nworld, m.nactuator),
            inputs=[
                d.qvel,
                d.moment_rowadr,
                d.moment_rownnz,
                d.moment_colind,
                d.actuator_moment,
            ],
            outputs=[d.actuator_velocity],
            device=device,
        )
    com_vel(m, d)
    passive(m, d)
    rne(m, d)
