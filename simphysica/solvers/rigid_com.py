# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Full-space COM position stage in the rigid solver buffer layout.

The kinematics stage provides world-space body and joint frames. Each
articulation uses the COM of its root subtree as the spatial reference point.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import warp as wp

from .rigid_types import JointType, vec10


@wp.kernel(enable_backward=False)
def _first_moments(
    mass: wp.array2d[float], centers: wp.array2d[wp.vec3], moments: wp.array2d[wp.vec3]
):
    w, b = wp.tid()
    moments[w, b] = mass[w % mass.shape[0], b] * centers[w, b]


@wp.kernel(enable_backward=False)
def _reduce_level(
    nodes: wp.array[int], parents: wp.array[int], moments: wp.array2d[wp.vec3]
):
    w, i = wp.tid()
    b = nodes[i]
    if b != 0:
        wp.atomic_add(moments, w, parents[b], moments[w, b])


@wp.kernel(enable_backward=False)
def _centroids(subtree_mass: wp.array2d[float], centers: wp.array2d[wp.vec3]):
    w, b = wp.tid()
    total = subtree_mass[w % subtree_mass.shape[0], b]
    if total != 0.0:
        centers[w, b] = centers[w, b] / total


@wp.kernel(enable_backward=False)
def _spatial_inertia(
    roots: wp.array[int],
    mass: wp.array2d[float],
    principal: wp.array2d[wp.vec3],
    center: wp.array2d[wp.vec3],
    orientation: wp.array2d[wp.mat33],
    centroids: wp.array2d[wp.vec3],
    out: wp.array2d[vec10],
):
    w, b = wp.tid()
    m = mass[w % mass.shape[0], b]
    r = center[w, b] - centroids[w, roots[b]]
    basis = orientation[w, b]
    tensor = basis @ wp.diag(principal[w % principal.shape[0], b]) @ wp.transpose(basis)
    # Parallel-axis shift, packed as diagonal, off-diagonal, first moment, mass.
    out[w, b] = vec10(
        tensor[0, 0] + m * (r[1] * r[1] + r[2] * r[2]),
        tensor[1, 1] + m * (r[0] * r[0] + r[2] * r[2]),
        tensor[2, 2] + m * (r[0] * r[0] + r[1] * r[1]),
        tensor[0, 1] - m * r[0] * r[1],
        tensor[0, 2] - m * r[0] * r[2],
        tensor[1, 2] - m * r[1] * r[2],
        m * r[0],
        m * r[1],
        m * r[2],
        m,
    )


@wp.kernel(enable_backward=False)
def _motion_axes(
    roots: wp.array[int],
    kinds: wp.array[int],
    starts: wp.array[int],
    owners: wp.array[int],
    rotation: wp.array2d[wp.mat33],
    anchor: wp.array2d[wp.vec3],
    axis: wp.array2d[wp.vec3],
    centroids: wp.array2d[wp.vec3],
    out: wp.array2d[wp.spatial_vector],
):
    w, j = wp.tid()
    b = owners[j]
    start = starts[j]
    kind = kinds[j]
    lever = centroids[w, roots[b]] - anchor[w, j]
    if kind == JointType.FREE or kind == JointType.BALL:
        # Free translations use world XYZ. Ball/free rotations use body XYZ.
        basis = wp.transpose(rotation[w, b])
        for k in range(3):
            offset = int(0)
            if kind == JointType.FREE:
                unit = wp.vec3()
                unit[k] = 1.0
                out[w, start + k] = wp.spatial_vector(wp.vec3(), unit)
                offset = 3
            spin = basis[k]
            out[w, start + offset + k] = wp.spatial_vector(spin, wp.cross(spin, lever))
    elif kind == JointType.HINGE:
        spin = axis[w, j]
        out[w, start] = wp.spatial_vector(spin, wp.cross(spin, lever))
    elif kind == JointType.SLIDE:
        out[w, start] = wp.spatial_vector(wp.vec3(), axis[w, j])


def com_pos(model, data):
    """Publish subtree COMs, root-centered spatial inertias, and joint motion axes."""
    device = data.subtree_com.device
    shape = (data.nworld, model.nbody)
    wp.launch(
        _first_moments,
        shape,
        inputs=[model.body_mass, data.xipos],
        outputs=[data.subtree_com],
        device=device,
    )
    for level in reversed(model.body_tree):
        wp.launch(
            _reduce_level,
            (data.nworld, level.size),
            inputs=[level, model.body_parentid],
            outputs=[data.subtree_com],
            device=device,
        )
    wp.launch(
        _centroids,
        shape,
        inputs=[model.body_subtreemass],
        outputs=[data.subtree_com],
        device=device,
    )
    wp.launch(
        _spatial_inertia,
        shape,
        inputs=[
            model.body_rootid,
            model.body_mass,
            model.body_inertia,
            data.xipos,
            data.ximat,
            data.subtree_com,
        ],
        outputs=[data.cinert],
        device=device,
    )
    wp.launch(
        _motion_axes,
        (data.nworld, model.njnt),
        inputs=[
            model.body_rootid,
            model.jnt_type,
            model.jnt_dofadr,
            model.jnt_bodyid,
            data.xmat,
            data.xanchor,
            data.xaxis,
            data.subtree_com,
        ],
        outputs=[data.cdof],
        device=device,
    )
