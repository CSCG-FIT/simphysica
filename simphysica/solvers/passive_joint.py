# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Rigid joint spring and damping forces in the rigid solver passive stage.

Tendon, flex, adhesion and fluid models are rejected by rigid_step. Body COM gravity compensation projects onto ancestor joint axes.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import warp as wp

from .rigid_kinematics import _compose, _orientation
from .rigid_transmission import _rotation_vector
from .rigid_types import DisableBit, JointType


@wp.func
def _coefficient(linear: float, poly: wp.vec2, x: float):
    return linear + poly[0] * x + poly[1] * x * x


@wp.kernel(enable_backward=False)
def _joint_forces(
    spring_enabled: bool,
    damper_enabled: bool,
    kind: wp.array[int],
    coord: wp.array[int],
    dof: wp.array[int],
    rest: wp.array2d[float],
    stiffness: wp.array2d[float],
    stiffness_poly: wp.array2d[wp.vec2],
    damping: wp.array2d[float],
    damping_poly: wp.array2d[wp.vec2],
    q: wp.array2d[float],
    v: wp.array2d[float],
    spring: wp.array2d[float],
    damper: wp.array2d[float],
):
    w, j = wp.tid()
    start = dof[j]
    first = coord[j]
    joint = kind[j]
    width = wp.where(
        joint == JointType.FREE, 6, wp.where(joint == JointType.BALL, 3, 1)
    )
    for k in range(width):
        i = start + k
        c = damping[w % damping.shape[0], i]
        poly = damping_poly[w % damping_poly.shape[0], i]
        force = float(0.0)
        if damper_enabled and (c != 0.0 or poly[0] != 0.0 or poly[1] != 0.0):
            speed = v[w, i]
            force = -speed * _coefficient(c, poly, wp.abs(speed))
        damper[w, i] = force

    k0 = stiffness[w % stiffness.shape[0], j]
    kp = stiffness_poly[w % stiffness_poly.shape[0], j]
    if not spring_enabled or (k0 == 0.0 and kp[0] == 0.0 and kp[1] == 0.0):
        for k in range(width):
            spring[w, start + k] = 0.0
        return

    rw = w % rest.shape[0]
    if width == 1:
        displacement = q[w, first] - rest[rw, first]
        spring[w, start] = -displacement * _coefficient(k0, kp, displacement)
        return

    if joint == JointType.FREE:
        translation = wp.vec3()
        for k in range(3):
            translation[k] = q[w, first + k] - rest[rw, first + k]
        restoring = -_coefficient(k0, kp, wp.length(translation)) * translation
        for k in range(3):
            spring[w, start + k] = restoring[k]
        first += 3
        start += 3

    inverse_rest = wp.quat(
        rest[rw, first],
        -rest[rw, first + 1],
        -rest[rw, first + 2],
        -rest[rw, first + 3],
    )
    rotation = _rotation_vector(_compose(inverse_rest, _orientation(q, w, first)))
    torque = -_coefficient(k0, kp, wp.length(rotation)) * rotation
    for k in range(3):
        spring[w, start + k] = torque[k]


@wp.kernel(enable_backward=False)
def _project_gravcomp(
    gravity: wp.array[wp.vec3],
    root: wp.array[int],
    mass: wp.array2d[float],
    compensation: wp.array2d[float],
    ancestor: wp.array2d[int],
    body_com: wp.array2d[wp.vec3],
    subtree_com: wp.array2d[wp.vec3],
    axes: wp.array2d[wp.spatial_vector],
    generalized: wp.array2d[float],
):
    world, dof = wp.tid()
    axis = axes[world, dof]
    # One thread per DOF sums the bodies in index order: an atomic sum over
    # (body, DOF) threads rounds differently from launch to launch.
    total = float(0.0)
    for body in range(1, ancestor.shape[0]):  # Skip the world body.
        factor = compensation[world % compensation.shape[0], body]
        if factor == 0.0 or ancestor[body, dof] == 0:
            continue
        force = (
            -gravity[world % gravity.shape[0]]
            * mass[world % mass.shape[0], body]
            * factor
        )
        # Translate this ancestor's motion axis from the tree COM to the body COM.
        offset = body_com[world, body] - subtree_com[world, root[body]]
        linear = wp.spatial_bottom(axis) + wp.cross(wp.spatial_top(axis), offset)
        total += wp.dot(linear, force)
    generalized[world, dof] = total


@wp.kernel(enable_backward=False)
def _sum_forces(
    actuator_compensates: wp.array[int],
    owner: wp.array[int],
    spring: wp.array2d[float],
    damper: wp.array2d[float],
    gravcomp: wp.array2d[float],
    total: wp.array2d[float],
):
    w, i = wp.tid()
    force = spring[w, i] + damper[w, i]
    if not actuator_compensates[owner[i]]:
        force += gravcomp[w, i]
    total[w, i] = force


def passive(m, d):
    """Publish rigid passive forces before the user callback runs."""
    disabled = m.opt.disableflags
    spring = not bool(disabled & DisableBit.SPRING)
    damper = not bool(disabled & DisableBit.DAMPER)
    d.qfrc_gravcomp.zero_()
    if not spring and not damper:
        d.qfrc_spring.zero_()
        d.qfrc_damper.zero_()
        d.qfrc_fluid.zero_()
        d.qfrc_passive.zero_()
        return

    device = d.qvel.device
    wp.launch(
        _joint_forces,
        (d.nworld, m.njnt),
        inputs=[
            spring,
            damper,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.qpos_spring,
            m.jnt_stiffness,
            m.jnt_stiffnesspoly,
            m.dof_damping,
            m.dof_dampingpoly,
            d.qpos,
            d.qvel,
        ],
        outputs=[d.qfrc_spring, d.qfrc_damper],
        device=device,
    )
    if not disabled & DisableBit.GRAVITY:
        wp.launch(
            _project_gravcomp,
            (d.nworld, m.nv),
            inputs=[
                m.opt.gravity,
                m.body_rootid,
                m.body_mass,
                m.body_gravcomp,
                m.body_isdofancestor,
                d.xipos,
                d.subtree_com,
                d.cdof,
            ],
            outputs=[d.qfrc_gravcomp],
            device=device,
        )
    d.qfrc_adhesion.zero_()
    wp.launch(
        _sum_forces,
        (d.nworld, m.nv),
        inputs=[
            m.jnt_actgravcomp,
            m.dof_jntid,
            d.qfrc_spring,
            d.qfrc_damper,
            d.qfrc_gravcomp,
        ],
        outputs=[d.qfrc_passive],
        device=device,
    )
    if m.callback.passive:
        m.callback.passive(m, d)
