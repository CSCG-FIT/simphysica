# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scalar joint-servo actuation in the rigid solver forward layout.

The Newton joint-target exporter emits stateless hinge/slide JOINT motors with
fixed gain and affine bias. See LICENSE.MuJoCo-Warp for the reference.
"""

import warp as wp

from .rigid_types import (
    BiasType,
    DisableBit,
    GainType,
    vec10,
)


@wp.kernel(enable_backward=False)
def _servo_force(
    ctrladr: wp.array[int],
    ctrllimited: wp.array[bool],
    ctrlrange: wp.array2d[wp.vec2],
    gaintype: wp.array[int],
    biastype: wp.array[int],
    gainprm: wp.array2d[vec10],
    biasprm: wp.array2d[vec10],
    forcelimited: wp.array[bool],
    forcerange: wp.array2d[wp.vec2],
    ctrl: wp.array2d[float],
    length: wp.array2d[float],
    velocity: wp.array2d[float],
    clamp_control: bool,
    actuator_force: wp.array2d[float],
    row_start: wp.array2d[int],
    row_width: wp.array2d[int],
    columns: wp.array2d[int],
    moments: wp.array2d[float],
    generalized: wp.array2d[float],
):
    world, motor = wp.tid()
    channel = ctrladr[motor]
    target = ctrl[world, channel]
    if clamp_control and ctrllimited[channel]:
        bounds = ctrlrange[world % ctrlrange.shape[0], channel]
        target = wp.clamp(target, bounds[0], bounds[1])
    pos, vel = length[world, motor], velocity[world, motor]
    g = gainprm[world % gainprm.shape[0], motor]
    gain = g[0]
    if gaintype[motor] == GainType.AFFINE:
        gain = g[0] + g[1] * pos + g[2] * vel
    bias = float(0)
    if biastype[motor] == BiasType.AFFINE:
        b = biasprm[world % biasprm.shape[0], motor]
        bias = b[0] + b[1] * pos + b[2] * vel
    force = gain * target + bias
    if forcelimited[motor]:
        bounds = forcerange[world % forcerange.shape[0], motor]
        force = wp.clamp(force, bounds[0], bounds[1])
    actuator_force[world, motor] = force
    start = row_start[world, motor]
    for slot in range(start, start + row_width[world, motor]):
        wp.atomic_add(
            generalized, world, columns[world, slot], moments[world, slot] * force
        )


@wp.kernel(enable_backward=False)
def _joint_force(
    dof_joint: wp.array[int],
    actgravcomp: wp.array[int],
    limited: wp.array[bool],
    limits: wp.array2d[wp.vec2],
    gravcomp: wp.array2d[float],
    gravity: bool,
    generalized: wp.array2d[float],
):
    world, dof = wp.tid()
    joint = dof_joint[dof]
    force = generalized[world, dof]
    if gravity and actgravcomp[joint]:
        force += gravcomp[world, dof]
    if limited[joint]:
        bounds = limits[world % limits.shape[0], joint]
        force = wp.clamp(force, bounds[0], bounds[1])
    generalized[world, dof] = force


def fwd_actuation(m, d):
    """Compute scalar actuator forces and their generalized joint forces."""
    flags = m.opt.disableflags
    d.qfrc_actuator.zero_()
    if not m.nactuator or flags & DisableBit.ACTUATION:
        d.act_dot.zero_()
        d.actuator_force.zero_()
        return
    device = d.qfrc_actuator.device
    wp.launch(
        _servo_force,
        (d.nworld, m.nactuator),
        inputs=[
            m.actuator_ctrladr,
            m.actuator_ctrllimited,
            m.actuator_ctrlrange,
            m.actuator_gaintype,
            m.actuator_biastype,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_forcelimited,
            m.actuator_forcerange,
            d.ctrl,
            d.actuator_length,
            d.actuator_velocity,
            not bool(flags & DisableBit.CLAMPCTRL),
            d.actuator_force,
            d.moment_rowadr,
            d.moment_rownnz,
            d.moment_colind,
            d.actuator_moment,
            d.qfrc_actuator,
        ],
        device=device,
    )
    wp.launch(
        _joint_force,
        (d.nworld, m.nv),
        inputs=[
            m.dof_jntid,
            m.jnt_actgravcomp,
            m.jnt_actfrclimited,
            m.jnt_actfrcrange,
            d.qfrc_gravcomp,
            not bool(flags & DisableBit.GRAVITY),
            d.qfrc_actuator,
        ],
        device=device,
    )
