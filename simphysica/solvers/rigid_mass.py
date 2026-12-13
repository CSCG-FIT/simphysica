# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Composite rigid-body inertia and joint-space mass in the rigid solver layout.

The position stage supplies body inertias and joint motion axes about their
common subtree COM frame. Tendon armature is a subsequent position-stage term.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import warp as wp

from .rigid_types import vec10


@wp.kernel(enable_backward=False)
def _accumulate_level(
    nodes: wp.array[int], parent: wp.array[int], composite: wp.array2d[vec10]
):
    world, k = wp.tid()
    body = nodes[k]
    ancestor = parent[body]
    if ancestor != 0:
        wp.atomic_add(composite, world, ancestor, composite[world, body])


@wp.func
def _momentum(inertia: vec10, motion: wp.spatial_vector):
    # Rotational tensor, first moment m*r, and mass in the subtree COM frame.
    rot = wp.mat33(
        inertia[0],
        inertia[3],
        inertia[4],
        inertia[3],
        inertia[1],
        inertia[5],
        inertia[4],
        inertia[5],
        inertia[2],
    )
    mr = wp.vec3(inertia[6], inertia[7], inertia[8])
    angular = wp.spatial_top(motion)
    linear = wp.spatial_bottom(motion)
    return wp.spatial_vector(
        rot * angular + wp.cross(mr, linear),
        wp.cross(angular, mr) + inertia[9] * linear,
    )


@wp.kernel(enable_backward=False)
def _project_mass(
    owners: wp.array[int],
    column_ids: wp.array[int],
    start: wp.array[int],
    width: wp.array[int],
    armature: wp.array2d[float],
    axes: wp.array2d[wp.spatial_vector],
    composite: wp.array2d[vec10],
    mass: wp.array2d[float],
):
    world, row = wp.tid()
    momentum = _momentum(composite[world, owners[row]], axes[world, row])
    # The compiler can omit zero couplings between same-body slider axes.
    # Only project the columns actually stored in this row.
    for slot in range(start[row], start[row] + width[row]):
        column = column_ids[slot]
        value = wp.dot(axes[world, column], momentum)
        if column == row:
            value += armature[world % armature.shape[0], row]
        mass[world, slot] = value


def assemble_crb(model, data):
    """Overwrite the composite body inertias and packed mass in existing buffers."""
    device = data.crb.device
    wp.copy(data.crb, data.cinert)
    for nodes in reversed(model.body_tree):
        wp.launch(
            _accumulate_level,
            (data.nworld, nodes.size),
            inputs=[nodes, model.body_parentid],
            outputs=[data.crb],
            device=device,
        )
    data.M.zero_()
    wp.launch(
        _project_mass,
        (data.nworld, model.nv),
        inputs=[
            model.dof_bodyid,
            model.M_colind,
            model.M_rowadr,
            model.M_rownnz,
            model.dof_armature,
            data.cdof,
            data.crb,
        ],
        outputs=[data.M],
        device=device,
    )
