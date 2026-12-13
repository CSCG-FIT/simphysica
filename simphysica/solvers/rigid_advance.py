# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Advance an implicitfast world once after the effective-inertia solve.

Rigid solver integration conventions.
quaternion conventions (see LICENSE.MuJoCo-Warp). The generalized velocity,
position and time updates and the overflow flags are local. Models with
activation states, control history or sleeping are rejected by rigid_step.
"""

from functools import cache

import warp as wp

from .rigid_types import JointType, OverflowType

_NEFC = wp.constant(int(OverflowType.NEFC))
_NNZ = wp.constant(int(OverflowType.NJMAX_NNZ))
_BROADPHASE = wp.constant(int(OverflowType.BROADPHASE))
_NARROWPHASE = wp.constant(int(OverflowType.NARROWPHASE))


@wp.kernel(enable_backward=False)
def _kick(
    dt: wp.array[float], acceleration: wp.array2d[float], velocity: wp.array2d[float]
):
    w, i = wp.tid()
    velocity[w, i] = velocity[w, i] + acceleration[w, i] * dt[w % dt.shape[0]]


@wp.func
def _rotate(q: wp.quat, omega: wp.vec3, dt: float):
    # Both four-tuples below are wxyz, NOT Warp's native xyzw arithmetic.
    # Body-local angular velocity gives a right-multiplied exponential step.
    q = wp.normalize(q)
    half = (dt * wp.length(omega)) * 0.5
    s = wp.normalize(omega) * wp.sin(half)
    c = wp.cos(half)
    return wp.normalize(
        wp.quat(
            q[0] * c - q[1] * s[0] - q[2] * s[1] - q[3] * s[2],
            q[0] * s[0] + q[1] * c + q[2] * s[2] - q[3] * s[1],
            q[0] * s[1] - q[1] * s[2] + q[2] * c + q[3] * s[0],
            q[0] * s[2] + q[1] * s[1] - q[2] * s[0] + q[3] * c,
        )
    )


@wp.kernel(enable_backward=False)
def _drift(
    dt: wp.array[float],
    types: wp.array[int],
    positions: wp.array[int],
    dofs: wp.array[int],
    velocity: wp.array2d[float],
    qpos: wp.array2d[float],
):
    w, j = wp.tid()
    h = dt[w % dt.shape[0]]
    p, v = positions[j], dofs[j]
    kind = types[j]
    if kind == JointType.FREE:
        for k in range(3):
            qpos[w, p + k] = qpos[w, p + k] + h * velocity[w, v + k]
    if kind == JointType.BALL or kind == JointType.FREE:
        qp = p + wp.where(kind == JointType.FREE, 3, 0)
        av = v + wp.where(kind == JointType.FREE, 3, 0)
        q = wp.quat(qpos[w, qp], qpos[w, qp + 1], qpos[w, qp + 2], qpos[w, qp + 3])
        omega = wp.vec3(velocity[w, av], velocity[w, av + 1], velocity[w, av + 2])
        end = _rotate(q, omega, h)
        for k in range(4):
            qpos[w, qp + k] = end[k]
    else:
        qpos[w, p] = qpos[w, p] + h * velocity[w, v]


@cache
def _clock(warn: int):
    """Advance time and record buffer overflows; warn bits select the printouts."""

    @wp.kernel(module="unique", enable_backward=False)
    def clock(
        dt: wp.array[float],
        sparse: bool,
        nefc: wp.array[int],
        time_in: wp.array[float],
        row_width: wp.array2d[int],
        row_start: wp.array2d[int],
        nworld: int,
        naconmax: int,
        njmax: int,
        njmax_nnz: int,
        nacon: wp.array[int],
        ncollision: wp.array[int],
        time_out: wp.array[float],
        overflow: wp.array[int],
    ):
        w = wp.tid()
        time_out[w] = time_in[w] + dt[w % dt.shape[0]]
        rows = nefc[w]
        if rows > njmax:
            if wp.static(bool(warn & int(OverflowType.NEFC))):
                wp.printf(
                    "nefc overflow - please increase njmax beyond %u\n"
                    "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.NEFC (or = 0 for all)\n",
                    njmax,
                )
            overflow[w] = overflow[w] | _NEFC
        elif rows > 0 and sparse:
            last = wp.min(rows, njmax) - 1
            if row_start[w, last] + row_width[w, last] > njmax_nnz:
                if wp.static(bool(warn & int(OverflowType.NJMAX_NNZ))):
                    wp.printf(
                        "njmax_nnz overflow - please increase njmax_nnz beyond %u\n"
                        "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.NJMAX_NNZ (or = 0 for all)\n",
                        njmax_nnz,
                    )
                overflow[w] = overflow[w] | _NNZ
        if ncollision[0] > naconmax:
            if w == 0 and wp.static(bool(warn & int(OverflowType.BROADPHASE))):
                wp.printf(
                    "broadphase overflow - please increase nconmax beyond %u or naconmax beyond %u\n"
                    "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.BROADPHASE (or = 0 for all)\n",
                    naconmax // nworld,
                    naconmax,
                )
            overflow[w] = overflow[w] | _BROADPHASE
        if nacon[0] > naconmax:
            if w == 0 and wp.static(bool(warn & int(OverflowType.NARROWPHASE))):
                wp.printf(
                    "narrowphase overflow - please increase nconmax beyond %u or naconmax beyond %u\n"
                    "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.NARROWPHASE (or = 0 for all)\n",
                    naconmax // nworld,
                    naconmax,
                )
            overflow[w] = overflow[w] | _NARROWPHASE

    return clock


def advance(m, d, qacc, qvel=None):
    """Advance once in place; use post-kick velocity unless explicitly supplied."""
    device = d.qpos.device
    wp.launch(
        _kick,
        dim=(d.nworld, m.nv),
        inputs=[m.opt.timestep, qacc],
        outputs=[d.qvel],
        device=device,
    )
    wp.launch(
        _drift,
        dim=(d.nworld, m.njnt),
        inputs=[
            m.opt.timestep,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            d.qvel if qvel is None else qvel,
        ],
        outputs=[d.qpos],
        device=device,
    )
    wp.launch(
        _clock(int(m.opt.warn_overflow)),
        dim=d.nworld,
        inputs=[
            m.opt.timestep,
            m.is_sparse,
            d.nefc,
            d.time,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.nworld,
            d.naconmax,
            d.njmax,
            d.njmax_nnz,
            d.nacon,
            d.ncollision,
        ],
        outputs=[d.time, d.overflow],
        device=device,
    )
    # The native warm start stores the constrained data acceleration, not a
    # caller-supplied integration buffer which can differ from it.
    wp.copy(d.qacc_warmstart, d.qacc)
