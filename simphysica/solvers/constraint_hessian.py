# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Newton Hessian of the full-space forward constraint solve (the rigid solver).

Only noncompact, nondeterministic IMPLICITFAST models enter here. The full
refresh assembles the dense base (plus the elliptic cone curvature) or the
sparse upper triangle from Jacobian block descriptors; the pyramidal
incremental update applies only the signed quadratic-state transitions. The
factorization and direction solve are in hessian_solve.

Dense: the factorizer reads the upper triangle. The stored lower triangle
nevertheless contains the constraint Gram matrix, unlike the CSR mass
contribution. Keep both halves as published by the reference.

Sparse (solver._update_gradient_init_h_sparse and solver._JTDACJ_sparse):
unlike the dense solver, only the upper triangle and its aligned row starts
are initialized.

Incremental: only transitions into or out of the quadratic region contribute
+/- D J'J. The producer publishes their row IDs in a separate list from the
state-change counter (which may also count a line-search exhaustion).

See LICENSE.MuJoCo-Warp for the reference implementation.
"""

from functools import lru_cache
from math import ceil

import warp as wp

from .hessian_solve import factor_direction
from .rigid_types import (
    MINVAL,
    TILE_SIZE_JTDAJ_DENSE,
    ConeType,
    ConstraintState,
    vec5,
)


@wp.func
def _active_weight(index: int, live: int, state: int, stiffness: float):
    if index < live and state == ConstraintState.QUADRATIC:
        return stiffness
    return 0.0


@lru_cache(maxsize=32)
def _assemble(width, height):
    area = width * width

    @wp.kernel(
        module="unique",
        enable_backward=False,
        grid_stride=False,
        module_options={"enable_mathdx_gemm": False},
    )
    def assemble(
        mass_row: wp.array[int],
        mass_col: wp.array[int],
        mass: wp.array2d[float],
        done: wp.array[bool],
        count: wp.array[int],
        capacity: int,
        jac: wp.array3d[float],
        state: wp.array2d[int],
        stiffness: wp.array2d[float],
        hessian: wp.array3d[float],
    ):
        world, lane = wp.tid()
        if done[world]:
            return

        # Transpose each stored lower-triangular CSR entry into an upper slot.
        # All lanes must participate in every collective, including the tail.
        entries = mass_col.shape[0]
        flat = wp.tile_zeros(shape=area, dtype=float, storage="shared")
        for base in range(0, entries, wp.block_dim()):
            slot = base + lane
            valid = slot < entries
            src = wp.min(slot, entries - 1)
            addr = mass_col[src] * width + mass_row[src]
            wp.tile_scatter_add(flat, addr, mass[world, src], valid)
        h = wp.tile_reshape(flat, (width, width))

        live = wp.min(count[world], capacity)
        for start in range(0, live, height):
            rows = wp.tile_load(jac[world], shape=(height, width), offset=(start, 0))
            weights = wp.tile_map(
                _active_weight,
                wp.tile_arange(height, dtype=int),
                wp.tile_ones(shape=height, dtype=int) * (live - start),
                wp.tile_load(state[world], shape=height, offset=start),
                wp.tile_load(stiffness[world], shape=height, offset=start),
            )
            weighted_t = wp.tile_map(
                wp.mul,
                wp.tile_transpose(rows),
                wp.tile_broadcast(weights, (width, height)),
            )
            h += wp.tile_matmul(weighted_t, rows)
        wp.tile_store(hessian[world], h)

    return assemble


@wp.kernel(enable_backward=False)
def _cone_curvature(
    ratio: wp.array[float],
    rows: wp.array[int],
    cols: wp.array[int],
    dist: wp.array[float],
    margin: wp.array[float],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    worlds: wp.array[int],
    jac: wp.array3d[float],
    weight: wp.array2d[float],
    state: wp.array2d[int],
    count: wp.array[int],
    residual: wp.array2d[float],
    done: wp.array[bool],
    capacity: int,
    partitions: int,
    h: wp.array3d[float],
):
    part, entry = wp.tid()
    i, j = rows[entry], cols[entry]
    for c in range(part, wp.min(count[0], capacity), partitions):
        w = worlds[c]
        if done[w] or dim[c] == 1 or dist[c] - margin[c] >= 0.0:
            continue
        nrow = address[c, 0]
        if nrow < 0 or state[w, nrow] != ConstraintState.CONE:
            continue
        f = friction[c]
        mu = f[0] * ratio[w % ratio.shape[0]]
        mu2 = mu * mu
        denom = mu2 * (1.0 + mu2)
        scale = weight[w, nrow] / wp.where(denom == 0.0, MINVAL, denom)
        if scale == 0.0:
            continue
        normal = residual[w, nrow] * mu
        ni = mu * jac[w, nrow, i]
        nj = mu * jac[w, nrow, j]
        # Project both columns onto the tangent direction without building C.
        norm2, ui, uj, gram = float(0.0), float(0.0), float(0.0), float(0.0)
        for k in range(1, dim[c]):
            r = address[c, k]
            if r >= 0:
                coef = f[k - 1]
                tangent = residual[w, r] * coef
                zi, zj = coef * jac[w, r, i], coef * jac[w, r, j]
                norm2 += tangent * tangent
                ui += tangent * zi
                uj += tangent * zj
                gram += zi * zj
        inv_norm = 1.0 / wp.max(wp.sqrt(norm2), MINVAL)
        ui = ui * inv_norm
        uj = uj * inv_norm
        radial = mu * normal * inv_norm
        curvature = scale * (
            ni * nj
            - mu * (ni * uj + nj * ui)
            + radial * ui * uj
            + (mu2 - radial) * gram
        )
        wp.atomic_add(h, w, i, j, curvature)


def add_dense_cone_curvature(m, d, ctx):
    """Add contact curvature to physical upper-triangle entries of the base Hessian.

    Full-space nondeterministic solves only. Each partition traverses a stripe
    of the global contact table; coalesced lanes work on adjacent matrix slots.
    """
    slots = m.dof_tri_row.size
    if slots == 0 or d.naconmax == 0:
        return
    device = ctx.h.device
    partitions = ceil(device.sm_count * 6 * 256 / slots) if device.is_cuda else 1
    contact = d.contact
    wp.launch(
        _cone_curvature,
        dim=(partitions, slots),
        inputs=[
            m.opt.impratio_invsqrt,
            m.dof_tri_row,
            m.dof_tri_col,
            contact.dist,
            contact.includemargin,
            contact.friction,
            contact.dim,
            contact.efc_address,
            contact.worldid,
            d.efc.J,
            d.efc.D,
            d.efc.state,
            d.nacon,
            ctx.Jaref,
            ctx.done,
            d.naconmax,
            partitions,
        ],
        outputs=[ctx.h],
        device=device,
    )


def assemble_dense_base(m, d, ctx):
    """Write M (upper only) + J.T @ diag(D_active) @ J to each live world.

    Padding is part of the dense Jacobian's column layout. A partially filled
    final tile is masked by nefc, not by stale row state. The elliptic curvature
    correction and large-block padding pass are separate adapter operations.
    """
    # Keep a nonzero static row height even for an empty constraint capacity:
    # in that case the Gram loop is empty and the result is just packed mass.
    height = max(1, min(TILE_SIZE_JTDAJ_DENSE, d.njmax))
    wp.launch_tiled(
        _assemble(m.nv_pad, height),
        dim=d.nworld,
        inputs=[
            m.M_hinit_i,
            m.M_colind,
            d.M,
            ctx.done,
            d.nefc,
            d.njmax,
            d.efc.J,
            d.efc.state,
            d.efc.D,
        ],
        outputs=[ctx.h],
        block_dim=m.block_dim.update_gradient_JTDAJ_dense,
        device=ctx.h.device,
    )


@wp.kernel(enable_backward=False)
def _seed_upper(
    nv: int,
    indices: wp.array2d[int],
    mass: wp.array2d[float],
    done: wp.array[bool],
    h: wp.array3d[float],
):
    w, i, j = wp.tid()
    if done[w] or j < (i // 8) * 8:
        return
    value = float(0.0)
    if i <= j and j < nv:
        entry = indices[j, i]
        if entry >= 0:
            value = mass[w, entry]
    elif i == j:
        value = 1.0
    h[w, i, j] = value


@wp.func
def _cone_entry(
    w: int,
    head: int,
    members: int,
    a: int,
    b: int,
    ratio: float,
    mu_vec: vec5,
    adr: wp.array2d[int],
    jac: wp.array3d[float],
    residual: wp.array2d[float],
    weight: wp.array2d[float],
):
    mu = mu_vec[0] * ratio
    mu2 = mu * mu
    denom = mu2 * (1.0 + mu2)
    scale = weight[w, head] / wp.where(denom == 0.0, MINVAL, denom)
    x0 = residual[w, head] * mu
    nrow = adr[w, head]
    za = mu * jac[w, 0, nrow + a]
    zb = mu * jac[w, 0, nrow + b]
    tangent = vec5()
    length2 = float(0.0)
    for dim in range(1, members):
        t = residual[w, head + dim] * mu_vec[dim - 1]
        tangent[dim - 1] = t
        length2 += t * t
    inv = 1.0 / wp.max(wp.sqrt(length2), MINVAL)
    pa, pb, gram = float(0.0), float(0.0), float(0.0)
    for dim in range(1, members):
        f = mu_vec[dim - 1]
        ra = adr[w, head + dim]
        va = f * jac[w, 0, ra + a]
        vb = f * jac[w, 0, ra + b]
        unit = tangent[dim - 1] * inv
        pa += unit * va
        pb += unit * vb
        gram += va * vb
    radial = mu * x0 * inv
    return scale * (
        za * zb - mu * (za * pb + zb * pa) + radial * pa * pb + (mu2 - radial) * gram
    )


@wp.kernel(enable_backward=False)
def _scatter_blocks(
    elliptic: bool,
    ratio: wp.array[float],
    friction: wp.array[vec5],
    dimension: wp.array[int],
    contact: wp.array2d[int],
    heads: wp.array2d[int],
    lengths: wp.array2d[int],
    count: wp.array[int],
    nnz: wp.array2d[int],
    adr: wp.array2d[int],
    col: wp.array3d[int],
    jac: wp.array3d[float],
    weight: wp.array2d[float],
    state: wp.array2d[int],
    residual: wp.array2d[float],
    done: wp.array[bool],
    slots: int,
    h: wp.array3d[float],
):
    w, slot, lane = wp.tid()
    if done[w]:
        return
    for group in range(slot, count[w], slots):
        head = heads[w, group]
        members = lengths[w, group]
        width = nnz[w, head]
        first = adr[w, head]
        # Each lane owns distinct pairs within a group. Atomic adds combine
        # only contributions shared with other constraint groups.
        for entry in range(lane, width * (width + 1) // 2, 32):
            b = int((wp.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
            a = entry - b * (b + 1) // 2
            value = float(0.0)
            if elliptic and state[w, head] == ConstraintState.CONE:
                cid = contact[w, head]
                value = _cone_entry(
                    w,
                    head,
                    wp.min(members, dimension[cid]),
                    a,
                    b,
                    ratio[w % ratio.shape[0]],
                    friction[cid],
                    adr,
                    jac,
                    residual,
                    weight,
                )
            else:
                for row in range(head, head + members):
                    if state[w, row] == ConstraintState.QUADRATIC:
                        base = adr[w, row]
                        value += (
                            jac[w, 0, base + a] * weight[w, row] * jac[w, 0, base + b]
                        )
            if value != 0.0:
                i, j = col[w, 0, first + a], col[w, 0, first + b]
                wp.atomic_add(h, w, wp.min(i, j), wp.max(i, j), value)


def assemble_sparse_hessian(m, d, ctx):
    """Overwrite the active worlds' full-refresh Hessian from live device data.

    Block heads may be in arbitrary order. Within each block, rows are
    consecutive and their ordered column supports agree; CSR addresses need
    not start at zero. Clipped contact blocks use only their allocated rows.
    """
    device = ctx.h.device
    wp.launch(
        _seed_upper,
        dim=ctx.h.shape,
        inputs=[m.nv, m.M_elemid, d.M, ctx.done],
        outputs=[ctx.h],
        device=device,
    )
    if d.njmax == 0:
        return
    efc = d.efc
    slots = (
        min(d.njmax, max(1, device.sm_count * 16 // d.nworld)) if device.is_cuda else 1
    )
    wp.launch(
        _scatter_blocks,
        dim=(d.nworld, slots, 32),
        inputs=[
            m.opt.cone == ConeType.ELLIPTIC,
            m.opt.impratio_invsqrt,
            d.contact.friction,
            d.contact.dim,
            efc.id,
            efc.jtdaj_adr,
            efc.jtdaj_nrow,
            efc.jtdaj_nblock,
            efc.J_rownnz,
            efc.J_rowadr,
            efc.J_colind,
            efc.J,
            efc.D,
            efc.state,
            ctx.Jaref,
            ctx.done,
            slots,
        ],
        outputs=[ctx.h],
        device=device,
    )


@wp.kernel(enable_backward=False)
def _dense_delta(
    ids: wp.array2d[int],
    counts: wp.array[int],
    active: wp.array[int],
    done: wp.array[bool],
    jac: wp.array3d[float],
    weight: wp.array2d[float],
    state: wp.array2d[int],
    h: wp.array3d[float],
):
    w, i, j = wp.tid()
    if done[w] or i > j:
        return
    # Each entry consumes the published change list in order, reducing once.
    delta = float(0.0)
    end = wp.min(counts[w], ids.shape[1])
    for k in range(end):
        row = ids[w, k]
        if row < 0 or row >= wp.min(active[w], weight.shape[1]):
            continue
        a, b = jac[w, row, i], jac[w, row, j]
        if a != 0.0 and b != 0.0:
            term = weight[w, row] * a * b
            if state[w, row] == ConstraintState.QUADRATIC:
                delta += term
            else:
                delta -= term
    if delta != 0.0:
        h[w, i, j] += delta


@wp.kernel(enable_backward=False)
def _sparse_delta(
    ids: wp.array2d[int],
    counts: wp.array[int],
    active: wp.array[int],
    done: wp.array[bool],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    jac: wp.array3d[float],
    weight: wp.array2d[float],
    state: wp.array2d[int],
    slots: int,
    h: wp.array3d[float],
):
    w, slot, lane = wp.tid()
    if done[w]:
        return
    for k in range(slot, wp.min(counts[w], ids.shape[1]), slots):
        row = ids[w, k]
        if row < 0 or row >= wp.min(active[w], weight.shape[1]):
            continue
        first, width = starts[w, row], widths[w, row]
        signed = weight[w, row]
        if state[w, row] != ConstraintState.QUADRATIC:
            signed = -signed
        for entry in range(lane, width * (width + 1) // 2, 32):
            b = (int(wp.sqrt(float(8 * entry + 1))) - 1) // 2
            a = entry - b * (b + 1) // 2
            v = signed * jac[w, 0, first + b] * jac[w, 0, first + a]
            if v != 0.0:
                i, j = cols[w, 0, first + b], cols[w, 0, first + a]
                wp.atomic_add(h, w, wp.min(i, j), wp.max(i, j), v)


def update_incremental_hessian(m, d, ctx):
    """Apply changed rows in place, leaving other worlds and padding untouched."""
    efc = d.efc
    ids = ctx.quad_changed_ids
    device = ctx.h.device
    if not ids.shape[1] or not m.nv:
        return
    common = [ids, ctx.quad_changed_count, d.nefc, ctx.done]
    if m.is_sparse:
        # the rigid solver _jtdaj_groups_per_world: a few resident waves of
        # 32-lane groups, which also fixes the CPU accumulation order.
        block, grid = wp.get_suggested_block_size(_sparse_delta, device)
        warps = max(1, block * grid // 32)
        slots = max(1, min(ids.shape[1], 6 * warps // d.nworld))
        wp.launch(
            _sparse_delta,
            dim=(d.nworld, slots, 32),
            inputs=[
                *common,
                efc.J_rowadr,
                efc.J_rownnz,
                efc.J_colind,
                efc.J,
                efc.D,
                efc.state,
                slots,
            ],
            outputs=[ctx.h],
            device=device,
        )
    else:
        wp.launch(
            _dense_delta,
            dim=(d.nworld, m.nv, m.nv),
            inputs=[*common, efc.J, efc.D, efc.state],
            outputs=[ctx.h],
            device=device,
        )


# the rigid solver solver._BLOCK_CHOLESKY_DIM: larger systems are padded.
_SMALL = 32


@wp.kernel(enable_backward=False)
def _pad_identity(nv: int, done: wp.array[bool], h: wp.array3d[float]):
    # Unit diagonal on the padding rows (solver._padding_h).
    world, k = wp.tid()
    if not done[world]:
        h[world, nv + k, nv + k] = 1.0


def _dense_hessian(m, d, ctx):
    device = ctx.h.device
    assemble_dense_base(m, d, ctx)
    if m.nv > _SMALL:
        wp.launch(
            _pad_identity,
            dim=(d.nworld, m.nv_pad - m.nv),
            inputs=[m.nv, ctx.done],
            outputs=[ctx.h],
            device=device,
        )
    if m.opt.cone == ConeType.ELLIPTIC:
        add_dense_cone_curvature(m, d, ctx)


def solve_full_newton_direction(m, d, ctx, blocks=None):
    """Build the full Hessian once and publish the search and decrement."""
    if m.is_sparse:
        assemble_sparse_hessian(m, d, ctx)
    else:
        _dense_hessian(m, d, ctx)
    factor_direction(m, d, ctx, blocks=blocks)


def solve_incremental_newton_direction(m, d, ctx, stable_fast):
    """Apply only quadratic-state Hessian deltas, then solve with live factors."""
    update_incremental_hessian(m, d, ctx)
    factor_direction(m, d, ctx, skip_unchanged=True, skip_noflip=stable_fast)
