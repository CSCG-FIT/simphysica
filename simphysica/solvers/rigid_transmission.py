# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Joint transmission lengths and sparse moment rows in the rigid solver layout.

See LICENSE.MuJoCo-Warp for the compatibility reference. Row storage is
reserved in actuator order from the fixed topology. Poses and gear values are
read at each position stage, including per-world gear fields.
"""

import numpy as np
import warp as wp

from .rigid_kinematics import _orientation, _rotate
from .rigid_types import JointType, TrnType


@wp.func
def _rotation_vector(q: wp.quat):
    # Scalar-first quaternion as stored in qpos. Use the short signed arc.
    axis = wp.vec3(q[1], q[2], q[3])
    sine = wp.length(axis)
    if sine == 0.0:
        return wp.vec3()
    angle = 2.0 * wp.atan2(sine, q[0])
    if angle > wp.pi:
        angle -= 2.0 * wp.pi
    return axis * angle / sine


@wp.kernel(enable_backward=False)
def _joint_rows(
    offsets: wp.array[int],
    transmission_type: wp.array[int],
    targets: wp.array[wp.vec2i],
    joint_type: wp.array[int],
    joint_coord: wp.array[int],
    joint_dof: wp.array[int],
    gears: wp.array2d[wp.spatial_vector],
    qpos: wp.array2d[float],
    length: wp.array2d[float],
    count: wp.array2d[int],
    start: wp.array2d[int],
    columns: wp.array2d[int],
    moment: wp.array2d[float],
):
    world, actuator = wp.tid()
    joint = targets[actuator][0]
    kind = joint_type[joint]
    coord = joint_coord[joint]
    dof = joint_dof[joint]
    row = offsets[actuator]
    start[world, actuator] = row
    gear = gears[world % gears.shape[0], actuator]
    if kind == JointType.HINGE or kind == JointType.SLIDE:
        count[world, actuator] = 1
        columns[world, row] = dof
        moment[world, row] = gear[0]
        length[world, actuator] = qpos[world, coord] * gear[0]
    else:
        angular_start = int(0)
        angular = wp.spatial_top(gear)
        if kind == JointType.FREE:
            count[world, actuator] = 6
            angular_start = 3
            angular = wp.spatial_bottom(gear)
            length[world, actuator] = 0.0
            for k in range(3):
                columns[world, row + k] = dof + k
                moment[world, row + k] = gear[k]
        else:
            count[world, actuator] = 3
        q = _orientation(qpos, world, coord + angular_start)
        if transmission_type[actuator] == TrnType.JOINTINPARENT:
            angular = _rotate(wp.quat(q[0], -q[1], -q[2], -q[3]), angular)
        if kind == JointType.BALL:
            length[world, actuator] = wp.dot(_rotation_vector(q), angular)
        for k in range(3):
            columns[world, row + angular_start + k] = dof + angular_start + k
            moment[world, row + angular_start + k] = angular[k]


def prepare_joint_transmission(m):
    """Per-actuator moment-row offsets of a model whose actuators all target joints."""
    if m.nactuator == 0:
        return None
    if not np.isin(
        m.actuator_trntype.numpy(), (TrnType.JOINT, TrnType.JOINTINPARENT)
    ).all():
        raise ValueError("joint transmission requires JOINT/JOINTINPARENT actuators")
    kinds = m.jnt_type.numpy()[m.actuator_trnid.numpy()[:, 0]]
    widths = np.select(
        [
            kinds == JointType.FREE,
            kinds == JointType.BALL,
            np.isin(kinds, (JointType.HINGE, JointType.SLIDE)),
        ],
        [6, 3, 1],
        default=0,
    )
    if (widths == 0).any():
        raise ValueError(
            "joint transmission requires free, ball, hinge or slide joints"
        )
    return wp.array(
        np.cumsum(widths) - widths, dtype=int, device=m.actuator_trntype.device
    )


def transmission(m, d, offsets):
    """Write actuator lengths and moment CSR; offsets from prepare_joint_transmission."""
    if m.nactuator:
        wp.launch(
            _joint_rows,
            (d.nworld, m.nactuator),
            inputs=[
                offsets,
                m.actuator_trntype,
                m.actuator_trnid,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.actuator_gear,
                d.qpos,
            ],
            outputs=[
                d.actuator_length,
                d.moment_rownnz,
                d.moment_rowadr,
                d.moment_colind,
                d.actuator_moment,
            ],
            device=d.qpos.device,
        )
