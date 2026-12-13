# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Force and activity of a rigid constraint row, for forward iteration.

Rigid solver integration conventions.
and its constitutive laws (see LICENSE.MuJoCo-Warp). No cost evaluation is
needed here; the line search evaluates its own cost, as in the reference.
"""

from functools import lru_cache

import warp as wp

from .contact_math import safe_div
from .rigid_types import ConstraintState, ConstraintType, vec5


@wp.func
def _elliptic_row(
    w: int,
    row: int,
    contact: int,
    total_contacts: wp.array[int],
    ratio: wp.array[float],
    dims: wp.array[int],
    friction: wp.array[vec5],
    addresses: wp.array2d[int],
    residual: wp.array2d[float],
    stiffness: wp.array2d[float],
):
    # An unallocated cone leaves all its rows untouched. Real contact IDs
    # index the global contact namespace, whereas row addresses are per world.
    if contact < 0 or contact >= total_contacts[0] or contact >= dims.shape[0]:
        return 0.0, int(-1)
    normal = addresses[contact, 0]
    if normal < 0:
        return 0.0, int(-1)
    coeff = friction[contact]
    mu = coeff[0] * ratio[w % ratio.shape[0]]
    tangent2 = float(0.0)
    weighted_component = float(0.0)
    for axis in range(1, dims[contact]):
        index = addresses[contact, axis]
        if index < 0:
            return 0.0, int(-1)
        scaled = residual[w, index] * coeff[axis - 1]
        tangent2 += scaled * scaled
        if index == row:
            weighted_component = scaled * coeff[axis - 1]
    n = residual[w, normal] * mu
    if tangent2 <= 0.0:
        t = 0.0
    else:
        t = wp.sqrt(tangent2)
    if n >= mu * t or (t <= 0.0 and n >= 0.0):
        return 0.0, int(ConstraintState.SATISFIED)
    if mu * n + t <= 0.0 or (t <= 0.0 and n < 0.0):
        return -stiffness[w, row] * residual[w, row], int(ConstraintState.QUADRATIC)
    dm = safe_div(stiffness[w, normal], mu * mu * (1.0 + mu * mu))
    normal_force = -dm * (n - mu * t) * mu
    if row == normal:
        return normal_force, int(ConstraintState.CONE)
    return -safe_div(normal_force, t) * weighted_component, int(ConstraintState.CONE)


@wp.func
def _scalar_row(row: int, ne: int, nf: int, value: float, d: float, loss: float):
    if row < ne:
        return -d * value, int(ConstraintState.QUADRATIC)
    if row < ne + nf:
        threshold = safe_div(loss, d)
        if value <= -threshold:
            return loss, int(ConstraintState.LINEARNEG)
        if value >= threshold:
            return -loss, int(ConstraintState.LINEARPOS)
        return -d * value, int(ConstraintState.QUADRATIC)
    if value >= 0.0:
        return 0.0, int(ConstraintState.SATISFIED)
    return -d * value, int(ConstraintState.QUADRATIC)


@lru_cache(maxsize=2)
def _rows(track):
    @wp.kernel(module="unique", enable_backward=False)
    def update(
        ratio: wp.array[float],
        ne: wp.array[int],
        nf: wp.array[int],
        count: wp.array[int],
        friction: wp.array[vec5],
        dims: wp.array[int],
        addresses: wp.array2d[int],
        kind: wp.array2d[int],
        cid: wp.array2d[int],
        d: wp.array2d[float],
        loss: wp.array2d[float],
        nacon: wp.array[int],
        residual: wp.array2d[float],
        exhausted: wp.array[bool],
        done: wp.array[bool],
        force: wp.array2d[float],
        state: wp.array2d[int],
        ids: wp.array2d[int],
        quad_count: wp.array[int],
        state_count: wp.array[int],
    ):
        w, slot = wp.tid()
        if done[w]:
            return
        if wp.static(track):
            if slot == 0 and exhausted[w]:
                wp.atomic_add(state_count, w, 1)
        end = wp.min(count[w], slot + 1)
        for row in range(slot, end):
            if kind[w, row] == ConstraintType.CONTACT_ELLIPTIC:
                value, zone = _elliptic_row(
                    w,
                    row,
                    cid[w, row],
                    nacon,
                    ratio,
                    dims,
                    friction,
                    addresses,
                    residual,
                    d,
                )
            else:
                value, zone = _scalar_row(
                    row, ne[w], nf[w], residual[w, row], d[w, row], loss[w, row]
                )
            if zone < 0:
                continue
            if wp.static(track):
                old = state[w, row]
                if old != zone:
                    wp.atomic_add(state_count, w, 1)
                    if (
                        old == ConstraintState.QUADRATIC
                        or zone == ConstraintState.QUADRATIC
                    ):
                        pos = wp.atomic_add(quad_count, w, 1)
                        ids[w, pos] = row
            force[w, row] = value
            state[w, row] = zone

    return update


def update_constraint_rows(model, data, context, track_changes=False):
    """Publish row forces/states and append changes to the caller's counters.

    Independent rows are processed in parallel. All counts and masks remain
    device-resident.
    """
    efc = data.efc
    contact = data.contact
    wp.launch(
        _rows(bool(track_changes)),
        (data.nworld, data.njmax),
        inputs=[
            model.opt.impratio_invsqrt,
            data.ne,
            data.nf,
            data.nefc,
            contact.friction,
            contact.dim,
            contact.efc_address,
            efc.type,
            efc.id,
            efc.D,
            efc.frictionloss,
            data.nacon,
            context.Jaref,
            context.ls_exhausted,
            context.done,
            efc.force,
            efc.state,
            context.quad_changed_ids,
            context.quad_changed_count,
            context.state_changed_count,
        ],
        device=efc.force.device,
    )
