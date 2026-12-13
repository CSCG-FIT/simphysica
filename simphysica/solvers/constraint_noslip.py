# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local full-space the rigid solver no-slip postsolve for opted-in models.

Compatibility reference: MuJoCo-Warp 3.17.0 solver.noslip (see LICENSE.MuJoCo-Warp).
Temporary mass factorization, inverse responses, friction sweeps, reaction
reconstruction and final state classification all run locally.
"""

import warp as wp

from .inertia import mul_inertia
from .noslip_sweeps import sweep_friction
from .rigid_kinematic_mask import (
    full_inertia_scale,
    movable_inertia_scale,
    movable_noslip_tolerance,
)
from .rigid_types import (
    MINVAL,
    ConstraintState,
    ConstraintType,
    vec5,
)


@wp.func
def _entry(
    sparse: bool,
    nv: int,
    w: int,
    row: int,
    rhs: int,
    jac: wp.array3d[float],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    response: wp.array3d[float],
):
    value = float(0.0)
    if sparse:
        first = starts[w, row]
        for k in range(first, first + widths[w, row]):
            value += jac[w, 0, k] * response[w, rhs, cols[w, 0, k]]
    else:
        for j in range(nv):
            value += jac[w, row, j] * response[w, rhs, j]
    return value


@wp.kernel(enable_backward=False)
def _blocks(
    sparse: bool,
    nv: int,
    counts: wp.array[int],
    dims: wp.array[int],
    addr: wp.array2d[int],
    kinds: wp.array2d[int],
    ids: wp.array2d[int],
    jac: wp.array3d[float],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    y: wp.array3d[float],
    blocks: wp.array2d[vec5],
):
    w, r = wp.tid()
    count = wp.min(counts[w], y.shape[1])
    if r >= count:
        return
    kind = kinds[w, r]
    block = vec5()
    if kind == ConstraintType.CONTACT_ELLIPTIC:
        contact = ids[w, r]
        first = addr[contact, 0] + 1
        end = first + dims[contact] - 1
        # The normal row is fixed during no-slip. A truncated cone is skipped.
        if r < first or end > count:
            return
        for t in range(r, end):
            block[t - first] = _entry(sparse, nv, w, r, t, jac, starts, widths, cols, y)
    elif (
        kind == ConstraintType.FRICTION_DOF
        or kind == ConstraintType.FRICTION_TENDON
        or kind == ConstraintType.CONTACT_PYRAMIDAL
    ):
        block[0] = _entry(sparse, nv, w, r, r, jac, starts, widths, cols, y)
        if kind == ConstraintType.CONTACT_PYRAMIDAL:
            first = addr[ids[w, r], 0]
            if (r - first) % 2 == 0 and r + 1 < count:
                block[1] = _entry(sparse, nv, w, r, r + 1, jac, starts, widths, cols, y)
    else:
        return
    blocks[w, r] = block


@wp.kernel(enable_backward=False)
def _factor_mass(
    counts: wp.array[int],
    starts: wp.array[int],
    widths: wp.array[int],
    cols: wp.array[int],
    mass: wp.array2d[float],
    lower: wp.array3d[float],
):
    w = wp.tid()
    if counts[w] == 0:
        return
    for i in range(starts.shape[0]):
        first = starts[i]
        root = cols[first]
        for j in range(i + 1):
            lower[w, i, j] = 0.0
        for p in range(first, first + widths[i]):
            lower[w, i, cols[p]] = mass[w, p]
        # Left-looking factorization. Entries between the tree root and the
        # diagonal may fill in even where the packed mass row has no entry.
        for j in range(root, i + 1):
            residual = lower[w, i, j]
            for k in range(cols[starts[j]], j):
                residual -= lower[w, i, k] * lower[w, j, k]
            if i == j:
                lower[w, i, j] = wp.sqrt(wp.max(residual, MINVAL))
            else:
                lower[w, i, j] = residual * (1.0 / lower[w, j, j])


@wp.kernel(enable_backward=False)
def _inverse_rows(
    sparse: bool,
    counts: wp.array[int],
    mass_starts: wp.array[int],
    mass_cols: wp.array[int],
    row_starts: wp.array2d[int],
    row_widths: wp.array2d[int],
    columns: wp.array3d[int],
    jac: wp.array3d[float],
    lower: wp.array3d[float],
    response: wp.array3d[float],
):
    w, r = wp.tid()
    if r >= counts[w]:
        return
    n = mass_starts.shape[0]
    if sparse:
        for j in range(n):
            response[w, r, j] = 0.0
        start = row_starts[w, r]
        for p in range(start, start + row_widths[w, r]):
            response[w, r, columns[w, 0, p]] = jac[w, 0, p]
    else:
        for j in range(n):
            response[w, r, j] = jac[w, r, j]
    # One RHS per active row. Reuse its output slice for both substitutions.
    for i in range(n):
        value = response[w, r, i]
        for j in range(mass_cols[mass_starts[i]], i):
            value -= lower[w, i, j] * response[w, r, j]
        response[w, r, i] = value / lower[w, i, i]
    for rev in range(n):
        i = n - rev - 1
        value = response[w, r, i]
        for j in range(i + 1, n):
            if mass_cols[mass_starts[j]] > i:
                break
            value -= lower[w, j, i] * response[w, r, j]
        response[w, r, i] = value / lower[w, i, i]


def factor_inverse_responses(m, d, lower, Y):
    """Write the active worlds' temporary lower factor of d.M and M^-1 J.T rows.

    Leave the upper triangle, empty worlds and unused constraint rows alone.
    These no-slip factors need not equal the factors saved by an earlier solve.
    """
    device = d.M.device
    e = d.efc
    wp.launch(
        _factor_mass,
        d.nworld,
        inputs=[d.nefc, m.M_rowadr, m.M_rownnz, m.M_colind, d.M],
        outputs=[lower],
        device=device,
    )
    wp.launch(
        _inverse_rows,
        (d.nworld, d.njmax),
        inputs=[
            m.is_sparse,
            d.nefc,
            m.M_rowadr,
            m.M_colind,
            e.J_rowadr,
            e.J_rownnz,
            e.J_colind,
            e.J,
            lower,
        ],
        outputs=[Y],
        device=device,
    )


def assemble_delassus(m, d, Y, A):
    """Fill the friction-row blocks of J Y, with Y[r,:] = M^-1 J[r,:]^T."""
    e = d.efc
    wp.launch(
        _blocks,
        (d.nworld, d.njmax),
        inputs=[
            m.is_sparse,
            m.nv,
            d.nefc,
            d.contact.dim,
            d.contact.efc_address,
            e.type,
            e.id,
            e.J,
            e.J_rowadr,
            e.J_rownnz,
            e.J_colind,
            Y,
        ],
        outputs=[A],
        device=Y.device,
    )


@wp.kernel(enable_backward=False)
def _reconstruct(
    final: bool,
    sparse: bool,
    counts: wp.array[int],
    smooth: wp.array2d[float],
    forces: wp.array2d[float],
    jac: wp.array3d[float],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    y: wp.array3d[float],
    acceleration: wp.array2d[float],
    reaction: wp.array2d[float],
):
    w, j = wp.tid()
    count = wp.min(counts[w], y.shape[1])
    if count == 0:
        return
    acc = smooth[w, j]
    force = float(0.0)
    for r in range(count):
        load = forces[w, r]
        if final and load == 0.0:
            continue
        acc += y[w, r, j] * load
        if final:
            if sparse:
                first = starts[w, r]
                for k in range(first, first + widths[w, r]):
                    if cols[w, 0, k] == j:
                        force += jac[w, 0, k] * load
                        break
            else:
                force += jac[w, r, j] * load
    acceleration[w, j] = acc
    if final:
        reaction[w, j] = force


def reconstruct(m, d, Y, *, final):
    """Publish qacc_smooth + Y.T @ force, and after PGS also J.T @ force."""
    e = d.efc
    wp.launch(
        _reconstruct,
        (d.nworld, m.nv),
        inputs=[
            final,
            m.is_sparse,
            d.nefc,
            d.qacc_smooth,
            e.force,
            e.J,
            e.J_rowadr,
            e.J_rownnz,
            e.J_colind,
            Y,
        ],
        outputs=[d.qacc, d.qfrc_constraint],
        device=Y.device,
    )


@wp.func
def _dual_cone_state(
    w: int,
    head: int,
    dim: int,
    count: int,
    friction: vec5,
    ratio: float,
    forces: wp.array2d[float],
):
    mu = friction[0] * ratio
    normal = forces[w, head] / wp.where(mu != 0.0, mu, MINVAL)
    squared = float(0.0)
    # The dual postsolve uses the contiguous allocated cone prefix, not the
    # individual axis addresses used by the forward constraint update.
    for axis in range(1, wp.min(dim, count - head)):
        coeff = friction[axis - 1]
        scaled = forces[w, head + axis] / wp.where(coeff != 0.0, coeff, MINVAL)
        squared += scaled * scaled
    tangent = wp.sqrt(squared)
    if mu * normal >= tangent:
        return int(ConstraintState.SATISFIED)
    if normal + mu * tangent <= 0.0:
        return int(ConstraintState.QUADRATIC)
    return int(ConstraintState.CONE)


@wp.kernel(enable_backward=False)
def _classify_rows(
    counts: wp.array[int],
    capacity: int,
    kinds: wp.array2d[int],
    loss: wp.array2d[float],
    forces: wp.array2d[float],
    contact_id: wp.array2d[int],
    address: wp.array2d[int],
    dimensions: wp.array[int],
    friction: wp.array[vec5],
    ratio: wp.array[float],
    states: wp.array2d[int],
):
    w, r = wp.tid()
    count = wp.min(counts[w], capacity)
    if r >= count:
        return
    kind = kinds[w, r]
    force = forces[w, r]
    state = int(ConstraintState.QUADRATIC)
    if kind == ConstraintType.CONTACT_ELLIPTIC:
        cid = contact_id[w, r]
        state = _dual_cone_state(
            w,
            address[cid, 0],
            dimensions[cid],
            count,
            friction[cid],
            ratio[w % ratio.shape[0]],
            forces,
        )
    elif kind == ConstraintType.FRICTION_DOF or kind == ConstraintType.FRICTION_TENDON:
        bound = loss[w, r]
        if force <= -bound:
            state = int(ConstraintState.LINEARPOS)
        elif force >= bound:
            state = int(ConstraintState.LINEARNEG)
    elif kind != ConstraintType.EQUALITY and force <= 0.0:
        state = int(ConstraintState.SATISFIED)
    states[w, r] = state


def classify_noslip_state(m, d):
    """Publish dual states from the final forces; leave inactive rows alone."""
    e = d.efc
    contact = d.contact
    wp.launch(
        _classify_rows,
        (d.nworld, d.njmax),
        inputs=[
            d.nefc,
            d.njmax,
            e.type,
            e.frictionloss,
            e.force,
            e.id,
            contact.efc_address,
            contact.dim,
            contact.friction,
            m.opt.impratio_invsqrt,
        ],
        outputs=[e.state],
        device=d.qacc.device,
    )


class NoslipWorkspace:
    """Fixed-shape no-slip work arrays for one (model, data) pair."""

    def __init__(self, m, d):
        nworld, nv, rows, device = d.nworld, m.nv, d.njmax, d.qacc.device
        self.lower = wp.empty((nworld, nv, nv), dtype=float, device=device)
        self.y = wp.empty((nworld, rows, nv), dtype=float, device=device)
        self.blocks = wp.empty((nworld, rows), dtype=vec5, device=device)
        self.full = wp.empty(nworld, dtype=float, device=device)
        self.movable = wp.empty(nworld, dtype=float, device=device)
        self.tolerance = wp.empty(nworld, dtype=float, device=device)
        self.never_skip = wp.zeros(nworld, dtype=bool, device=device)


def noslip(m, d, work=None, *, kinematic=None):
    """Full-space no-slip postsolve (the rigid solver solver.noslip).

    With ``kinematic`` (see rigid_kinematic_mask) the per-world tolerance targets
    the movable-DOF inertia trace; residuals keep the full-trace scale.
    """
    if not d.njmax or not m.nv:
        return
    if work is None:
        work = NoslipWorkspace(m, d)
    full_inertia_scale(m, d, work.full)
    tolerance = m.opt.noslip_tolerance
    if kinematic is not None:
        movable_inertia_scale(m, d, work.movable, kinematic)
        movable_noslip_tolerance(m, d, work.full, work.movable, work.tolerance)
        tolerance = work.tolerance
    e = d.efc
    factor_inverse_responses(m, d, work.lower, work.y)
    assemble_delassus(m, d, work.y, work.blocks)
    reconstruct(m, d, work.y, final=False)
    sweep_friction(m, d, work.y, work.blocks, work.full, tolerance)
    reconstruct(m, d, work.y, final=True)
    classify_noslip_state(m, d)
    mul_inertia(m, d, e.Ma, d.qacc, work.never_skip)
