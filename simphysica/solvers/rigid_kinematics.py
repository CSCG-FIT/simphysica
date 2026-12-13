# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""World-frame kinematics for the compiled the rigid solver rigid model layout.

Quaternions in these arrays are scalar-first, including arrays typed wp.quat.
The world body pose and welded world geometry are initialized by make_data.
Camera/light tracking and flexible geometry have separate position-stage calls.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import warp as wp

from .rigid_types import JointType


@wp.func
def _compose(p: wp.quat, q: wp.quat):
    return wp.quat(
        p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
        p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
        p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
    )


@wp.func
def _rotate(q: wp.quat, v: wp.vec3):
    u = wp.vec3(q[1], q[2], q[3])
    return (
        2.0 * (wp.dot(u, v) * u)
        + (q[0] * q[0] - wp.dot(u, u)) * v
        + 2.0 * q[0] * wp.cross(u, v)
    )


@wp.func
def _matrix(q: wp.quat):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return wp.mat33(
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    )


@wp.func
def _orientation(coords: wp.array2d[float], w: int, start: int):
    return wp.normalize(
        wp.quat(
            coords[w, start],
            coords[w, start + 1],
            coords[w, start + 2],
            coords[w, start + 3],
        )
    )


@wp.kernel(enable_backward=False)
def _body_level(
    nodes: wp.array[int],
    parents: wp.array[int],
    mocap: wp.array[int],
    first: wp.array[int],
    count: wp.array[int],
    bind_pos: wp.array2d[wp.vec3],
    bind_rot: wp.array2d[wp.quat],
    marker_pos: wp.array2d[wp.vec3],
    marker_rot: wp.array2d[wp.quat],
    kinds: wp.array[int],
    coord: wp.array[int],
    pivots: wp.array2d[wp.vec3],
    axes: wp.array2d[wp.vec3],
    q: wp.array2d[float],
    q0: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    anchor: wp.array2d[wp.vec3],
    axis: wp.array2d[wp.vec3],
):
    w, slot = wp.tid()
    b = nodes[slot]
    start = first[b]
    if count[b] == 1 and kinds[start] == JointType.FREE:
        free = coord[start]
        p = wp.vec3(q[w, free], q[w, free + 1], q[w, free + 2])
        xpos[w, b] = p
        xquat[w, b] = _orientation(q, w, free + 3)
        anchor[w, start] = p
        axis[w, start] = axes[w % axes.shape[0], start]
        return

    marker = mocap[b]
    if marker >= 0:
        offset = marker_pos[w, marker]
        rotation = marker_rot[w, marker]
    else:
        offset = bind_pos[w % bind_pos.shape[0], b]
        rotation = bind_rot[w % bind_rot.shape[0], b]
    parent = parents[b]
    parent_rotation = xquat[w, parent]
    p = xpos[w, parent] + _rotate(parent_rotation, offset)
    r = _compose(parent_rotation, rotation)

    # Multiple joints attached to one body are applied in declaration order.
    for j in range(start, start + count[b]):
        kind, i = kinds[j], coord[j]
        local_p = pivots[w % pivots.shape[0], j]
        local_axis = axes[w % axes.shape[0], j]
        pivot = p + _rotate(r, local_p)
        direction = _rotate(r, local_axis)
        anchor[w, j] = pivot
        axis[w, j] = direction
        if kind == JointType.SLIDE:
            p += direction * (q[w, i] - q0[w % q0.shape[0], i])
        else:
            if kind == JointType.BALL:
                turn = _orientation(q, w, i)
            else:  # hinge
                half_angle = 0.5 * (q[w, i] - q0[w % q0.shape[0], i])
                v = local_axis * wp.sin(half_angle)
                turn = wp.quat(wp.cos(half_angle), v[0], v[1], v[2])
            r = _compose(r, turn)
            p = pivot - _rotate(r, local_p)
    xpos[w, b] = p
    xquat[w, b] = wp.normalize(r)


@wp.kernel(enable_backward=False)
def _body_frames(
    pos: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.quat],
    ipos: wp.array2d[wp.vec3],
    irot: wp.array2d[wp.quat],
    matrix: wp.array2d[wp.mat33],
    center: wp.array2d[wp.vec3],
    basis: wp.array2d[wp.mat33],
):
    w, b = wp.tid()
    q = rot[w, b]
    matrix[w, b] = _matrix(q)
    center[w, b] = pos[w, b] + _rotate(q, ipos[w % ipos.shape[0], b])
    basis[w, b] = _matrix(_compose(q, irot[w % irot.shape[0], b]))


@wp.kernel(enable_backward=False)
def _attached_frames(
    geom: bool,
    owners: wp.array[int],
    roots: wp.array[int],
    welds: wp.array[int],
    markers: wp.array[int],
    local_p: wp.array2d[wp.vec3],
    local_r: wp.array2d[wp.quat],
    pos: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.quat],
    center: wp.array2d[wp.vec3],
    basis: wp.array2d[wp.mat33],
):
    w, k = wp.tid()
    b = owners[k]
    if geom and welds[b] == 0 and markers[roots[b]] < 0:
        return
    q = rot[w, b]
    center[w, k] = pos[w, b] + _rotate(q, local_p[w % local_p.shape[0], k])
    basis[w, k] = _matrix(_compose(q, local_r[w % local_r.shape[0], k]))


@wp.kernel(enable_backward=False)
def _all_geom_frames(
    owners: wp.array[int],
    local_p: wp.array2d[wp.vec3],
    local_r: wp.array2d[wp.quat],
    pos: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.quat],
    center: wp.array2d[wp.vec3],
    basis: wp.array2d[wp.mat33],
):
    w, k = wp.tid()
    b = owners[k]
    q = rot[w, b]
    center[w, k] = pos[w, b] + _rotate(q, local_p[w % local_p.shape[0], k])
    basis[w, k] = _matrix(_compose(q, local_r[w % local_r.shape[0], k]))


def init_static_geom_frames(m, d):
    """Initialize world-frame transforms of all geoms, including world-welded ones."""
    kinematics(m, d)
    if m.ngeom:
        wp.launch(
            _all_geom_frames,
            (d.nworld, m.ngeom),
            inputs=[
                m.geom_bodyid,
                m.geom_pos,
                m.geom_quat,
                d.xpos,
                d.xquat,
            ],
            outputs=[d.geom_xpos, d.geom_xmat],
            device=d.xpos.device,
        )


def kinematics(m, d):
    """Publish rigid world transforms and pre-joint anchors/axes in place."""
    device = d.xpos.device
    # Level zero contains only the initialized world body.
    for level in m.body_tree[1:]:
        wp.launch(
            _body_level,
            (d.nworld, level.size),
            inputs=[
                level,
                m.body_parentid,
                m.body_mocapid,
                m.body_jntadr,
                m.body_jntnum,
                m.body_pos,
                m.body_quat,
                d.mocap_pos,
                d.mocap_quat,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_pos,
                m.jnt_axis,
                d.qpos,
                m.qpos0,
            ],
            outputs=[d.xpos, d.xquat, d.xanchor, d.xaxis],
            device=device,
        )
    wp.launch(
        _body_frames,
        (d.nworld, m.nbody),
        inputs=[d.xpos, d.xquat, m.body_ipos, m.body_iquat],
        outputs=[d.xmat, d.xipos, d.ximat],
        device=device,
    )
    for geom, n, owners, p, r, xp, xm in (
        (
            True,
            m.ngeom,
            m.geom_bodyid,
            m.geom_pos,
            m.geom_quat,
            d.geom_xpos,
            d.geom_xmat,
        ),
        (
            False,
            m.nsite,
            m.site_bodyid,
            m.site_pos,
            m.site_quat,
            d.site_xpos,
            d.site_xmat,
        ),
    ):
        if n:
            wp.launch(
                _attached_frames,
                (d.nworld, n),
                inputs=[
                    geom,
                    owners,
                    m.body_rootid,
                    m.body_weldid,
                    m.body_mocapid,
                    p,
                    r,
                    d.xpos,
                    d.xquat,
                ],
                outputs=[xp, xm],
                device=device,
            )
