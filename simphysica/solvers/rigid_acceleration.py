# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the smooth acceleration for the stateless rigid implicitfast profile.

The effective inertia H = M - dt * df/dv (the rigid solver
``derivative.deriv_smooth_vel``) and the nonconstraint generalized force
qfrc_smooth (``forward.fwd_acceleration`` and ``support.apply_ft``); see
LICENSE.MuJoCo-Warp. The matrix and moment-row layouts are the compiled
model's; moment arms, forces and all numerical parameters are live device
data. No generalized accelerations or constraint reactions are computed here.
"""

import warp as wp

from .rigid_types import (
    BiasType,
    DisableBit,
    GainType,
    vec10,
)


@wp.func
def _actuator_slope(
    w: int,
    a: int,
    gain_type: wp.array[int],
    bias_type: wp.array[int],
    gain: wp.array2d[vec10],
    bias: wp.array2d[vec10],
    limited: wp.array[bool],
    limits: wp.array2d[wp.vec2],
    force: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    if limited[a]:
        bounds = limits[w % limits.shape[0], a]
        if force[w, a] <= bounds[0] or force[w, a] >= bounds[1]:
            return 0.0
    slope = float(0.0)
    if bias_type[a] == BiasType.AFFINE:
        slope = bias[w % bias.shape[0], a][2]
    if gain_type[a] == GainType.AFFINE:
        kv = gain[w % gain.shape[0], a][2]
        if kv != 0.0:
            slope += kv * ctrl[w, a]
    return slope


@wp.kernel(enable_backward=False)
def _assemble(
    row: wp.array[int],
    col: wp.array[int],
    address: wp.array2d[int],
    gain_type: wp.array[int],
    bias_type: wp.array[int],
    gain: wp.array2d[vec10],
    bias: wp.array2d[vec10],
    limited: wp.array[bool],
    limits: wp.array2d[wp.vec2],
    force: wp.array2d[float],
    ctrl: wp.array2d[float],
    nnz: wp.array2d[int],
    start: wp.array2d[int],
    columns: wp.array2d[int],
    moment: wp.array2d[float],
    linear: wp.array2d[float],
    poly: wp.array2d[wp.vec2],
    velocity: wp.array2d[float],
    dt: wp.array[float],
    mass: wp.array2d[float],
    out: wp.array2d[float],
):
    w, k = wp.tid()
    i, j = row[k], col[k]
    dst = address[i, j]
    if dst < 0:
        return
    # Each output owns its reduction. Stable actuator order requires neither
    # atomic floating-point sums nor a dense DOF-by-DOF work matrix.
    deriv = float(0.0)
    for a in range(gain_type.shape[0]):
        first = start[w, a]
        for r in range(nnz[w, a]):
            ri = first + r
            if columns[w, ri] != i or moment[w, ri] == 0.0:
                continue
            for s in range(r + 1):
                sj = first + s
                if columns[w, sj] == j and moment[w, sj] != 0.0:
                    slope = _actuator_slope(
                        w,
                        a,
                        gain_type,
                        bias_type,
                        gain,
                        bias,
                        limited,
                        limits,
                        force,
                        ctrl,
                    )
                    if slope != 0.0:
                        deriv += (moment[w, ri] * moment[w, sj]) * slope
    if i == j:
        speed = wp.abs(velocity[w, i])
        coeff = poly[w % poly.shape[0], i]
        damping = linear[w % linear.shape[0], i]
        damping += 2.0 * coeff[0] * speed
        damping += 3.0 * coeff[1] * speed * speed
        deriv -= damping
    out[w, dst] = mass[w, dst] - deriv * dt[w % dt.shape[0]]


def effective_inertia(m, d, out):
    """Write H = M - dt * d(actuator + damping force)/dv into out (M layout)."""
    # Pinned 3.17 copies M when EITHER of the two bits is disabled. Do not
    # independently re-enable the remaining derivative in this branch.
    if m.opt.disableflags & (DisableBit.ACTUATION | DisableBit.DAMPER):
        wp.copy(out, d.M)
        return
    out.zero_()
    wp.launch(
        _assemble,
        dim=(d.nworld, m.M_fullm_i.size),
        inputs=[
            m.M_fullm_i,
            m.M_fullm_j,
            m.M_elemid,
            m.actuator_gaintype,
            m.actuator_biastype,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_forcelimited,
            m.actuator_forcerange,
            d.actuator_force,
            d.ctrl,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
            d.actuator_moment,
            m.dof_damping,
            m.dof_dampingpoly,
            d.qvel,
            m.opt.timestep,
            d.M,
        ],
        outputs=[out],
        device=d.M.device,
    )


@wp.kernel(enable_backward=False)
def _smooth_force(
    dof_body: wp.array[int],
    root: wp.array[int],
    subtree_size: wp.array[int],
    passive: wp.array2d[float],
    bias: wp.array2d[float],
    actuator: wp.array2d[float],
    applied: wp.array2d[float],
    cdof: wp.array2d[wp.spatial_vector],
    subtree_com: wp.array2d[wp.vec3],
    xipos: wp.array2d[wp.vec3],
    wrench: wp.array2d[wp.spatial_vector],
    out: wp.array2d[float],
):
    w, i = wp.tid()
    body = dof_body[i]
    base_force = passive[w, i] - bias[w, i] + actuator[w, i] + applied[w, i]

    # cdof is [angular, linear] at the root subtree COM in world axes;
    # xfrc_applied is [force, torque] at each body's own COM in world axes.
    motion = cdof[w, i]
    angular = wp.spatial_top(motion)
    dual_order = wp.spatial_vector(wp.spatial_bottom(motion), angular)
    origin = subtree_com[w, root[body]]
    projected = float(0.0)
    # The compiled depth-first body layout makes each subtree contiguous.
    for child in range(body, body + subtree_size[body]):
        load = wrench[w, child]
        if load == wp.spatial_vector():
            continue
        shift = wp.cross(angular, xipos[w, child] - origin)
        projected += wp.dot(dual_order, load) + wp.dot(shift, wp.spatial_top(load))
    out[w, i] = base_force + projected


def assemble_smooth_force(model, data):
    """Overwrite data.qfrc_smooth for every world/DOF, without host readback."""
    wp.launch(
        _smooth_force,
        dim=(data.nworld, model.nv),
        inputs=[
            model.dof_bodyid,
            model.body_rootid,
            model.body_subtreenum,
            data.qfrc_passive,
            data.qfrc_bias,
            data.qfrc_actuator,
            data.qfrc_applied,
            data.cdof,
            data.subtree_com,
            data.xipos,
            data.xfrc_applied,
        ],
        outputs=[data.qfrc_smooth],
        device=data.qfrc_smooth.device,
    )
