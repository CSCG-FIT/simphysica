# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Recursive Newton–Euler forces in the rigid solver spatial layout.

Motion and force vectors store their angular part first, in world axes at the
root subtree COM. See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import warp as wp

from .rigid_mass import _momentum
from .rigid_types import DisableBit, vec10


@wp.kernel(enable_backward=False)
def _body_wrench(
    nodes: wp.array[int],
    parents: wp.array[int],
    start: wp.array[int],
    width: wp.array[int],
    gravity: wp.array[wp.vec3],
    use_gravity: bool,
    with_acceleration: bool,
    inertia: wp.array2d[vec10],
    axes: wp.array2d[wp.spatial_vector],
    rates: wp.array2d[wp.spatial_vector],
    velocity: wp.array2d[wp.spatial_vector],
    qvel: wp.array2d[float],
    qacc: wp.array2d[float],
    acceleration: wp.array2d[wp.spatial_vector],
    wrench: wp.array2d[wp.spatial_vector],
):
    w, slot = wp.tid()
    body = nodes[slot]
    if body == 0:
        base = wp.vec3()
        if use_gravity:
            base = -gravity[w % gravity.shape[0]]
        acceleration[w, body] = wp.spatial_vector(wp.vec3(), base)
        wrench[w, body] = wp.spatial_vector()
        return

    a = acceleration[w, parents[body]]
    for i in range(start[body], start[body] + width[body]):
        a += rates[w, i] * qvel[w, i]
        if with_acceleration:
            a += axes[w, i] * qacc[w, i]
    acceleration[w, body] = a
    twist = velocity[w, body]
    moment = _momentum(inertia[w, body], twist)
    spin = wp.spatial_top(twist)
    linear_momentum = wp.spatial_bottom(moment)
    torque = wp.cross(spin, wp.spatial_top(moment)) + wp.cross(
        wp.spatial_bottom(twist), linear_momentum
    )
    wrench[w, body] = _momentum(inertia[w, body], a) + wp.spatial_vector(
        torque, wp.cross(spin, linear_momentum)
    )


@wp.kernel(enable_backward=False)
def _pull_to_parent(
    nodes: wp.array[int], parents: wp.array[int], wrench: wp.array2d[wp.spatial_vector]
):
    w, slot = wp.tid()
    body = nodes[slot]
    wp.atomic_add(wrench, w, parents[body], wrench[w, body])


@wp.kernel(enable_backward=False)
def _joint_force(
    owner: wp.array[int],
    axes: wp.array2d[wp.spatial_vector],
    wrench: wp.array2d[wp.spatial_vector],
    bias: wp.array2d[float],
):
    w, i = wp.tid()
    bias[w, i] = wp.dot(axes[w, i], wrench[w, owner[i]])


def rne(m, d, flg_acc=False):
    """Publish cacc, accumulated cfrc_int and generalized qfrc_bias in place."""
    device = d.qfrc_bias.device
    for nodes in m.body_tree:
        wp.launch(
            _body_wrench,
            (d.nworld, nodes.size),
            inputs=[
                nodes,
                m.body_parentid,
                m.body_dofadr,
                m.body_dofnum,
                m.opt.gravity,
                not bool(m.opt.disableflags & DisableBit.GRAVITY),
                flg_acc,
                d.cinert,
                d.cdof,
                d.cdof_dot,
                d.cvel,
                d.qvel,
                d.qacc,
            ],
            outputs=[d.cacc, d.cfrc_int],
            device=device,
        )
    # Level zero is the world. Include all root wrenches in its final value.
    for level in range(len(m.body_tree) - 1, 0, -1):
        nodes = m.body_tree[level]
        wp.launch(
            _pull_to_parent,
            (d.nworld, nodes.size),
            inputs=[nodes, m.body_parentid],
            outputs=[d.cfrc_int],
            device=device,
        )
    wp.launch(
        _joint_force,
        (d.nworld, m.nv),
        inputs=[m.dof_bodyid, d.cdof, d.cfrc_int],
        outputs=[d.qfrc_bias],
        device=device,
    )
