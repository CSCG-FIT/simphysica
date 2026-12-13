# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Forward constraint solve driver for the admitted the rigid solver layout.

The caller (rigid_step) owns the context, empty models and postsolve
no-slip. The full-space initializer preserves kinematic inertia scaling.
"""

import warp as wp

from .constraint_gradient import update_gradient
from .constraint_iteration import iteration
from .constraint_projection import update_constraint
from .inertia import mul_inertia
from .rigid_kinematic_mask import full_inertia_scale, movable_inertia_scale
from .rigid_types import ConeType, DisableBit, SolverType


@wp.kernel(enable_backward=False)
def _seed(
    warm: bool,
    sparse: bool,
    rows: wp.array[int],
    previous: wp.array2d[float],
    smooth: wp.array2d[float],
    acceleration: wp.array2d[float],
    reaction: wp.array2d[float],
):
    w, i = wp.tid()
    if warm and rows[w] > 0:
        acceleration[w, i] = previous[w, i]
    else:
        acceleration[w, i] = smooth[w, i]
    if sparse and rows[w] == 0:
        reaction[w, i] = 0.0


def initialize_acceleration(m, d):
    wp.launch(
        _seed,
        (d.nworld, m.nv),
        inputs=[
            not bool(m.opt.disableflags & DisableBit.WARMSTART),
            m.is_sparse,
            d.nefc,
            d.qacc_warmstart,
            d.qacc_smooth,
        ],
        outputs=[d.qacc, d.qfrc_constraint],
        device=d.qacc.device,
    )


@wp.kernel(enable_backward=False)
def _initial_residual(
    sparse: bool,
    chunk: int,
    split: bool,
    nv: int,
    count: wp.array[int],
    acc: wp.array2d[float],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    jac: wp.array3d[float],
    reference: wp.array2d[float],
    out: wp.array2d[float],
):
    world, row, part = wp.tid()
    if row >= count[world]:
        return
    dot = float(0.0)
    if sparse:
        start = starts[world, row]
        for k in range(start, start + widths[world, row]):
            dot += jac[world, 0, k] * acc[world, cols[world, 0, k]]
    else:
        first = chunk * part
        for col in range(first, wp.min(first + chunk, nv)):
            dot += jac[world, row, col] * acc[world, col]
    if part == 0:
        dot -= reference[world, row]
    if split:
        wp.atomic_add(out, world, row, dot)
    else:
        out[world, row] = dot


def initialize_context(m, d, ctx, kinematic=None):
    """Initialize an already allocated forward SolverContext in place.

    The driver has already selected the initial acceleration; the initial
    gradient is refreshed separately after the constraint force is published.
    ``kinematic`` (see rigid_kinematic_mask) excludes kinematic bodies' locking
    armature from the convergence scale; without it the full trace is used.
    """
    device = d.qacc.device
    if kinematic is not None:
        # The artificial armature of a kinematic DOF must not loosen convergence.
        movable_inertia_scale(m, d, ctx.inertia_scale, kinematic)
    else:
        full_inertia_scale(m, d, ctx.inertia_scale)
    d.solver_niter.zero_()
    ctx.search_dot.zero_()
    ctx.done.zero_()

    # The split dense path clears even inactive slots before reducing chunks;
    # CSR and short dense rows leave inactive residuals untouched.
    split = not m.is_sparse and m.nv > 50
    chunk = 20 if split else m.nv
    parts = (m.nv + 19) // 20 if split else 1
    if split:
        ctx.Jaref.zero_()
    efc = d.efc
    wp.launch(
        _initial_residual,
        (d.nworld, d.njmax, parts),
        inputs=[
            m.is_sparse,
            chunk,
            split,
            m.nv,
            d.nefc,
            d.qacc,
            efc.J_rowadr,
            efc.J_rownnz,
            efc.J_colind,
            efc.J,
            efc.aref,
        ],
        outputs=[ctx.Jaref],
        device=device,
    )
    mul_inertia(m, d, efc.Ma, d.qacc, ctx.done)
    update_constraint(m, d, ctx)


@wp.kernel(module="unique", enable_backward=False)
def _cg_seed(
    width: int,
    tolerance: wp.array[float],
    scale: wp.array[float],
    grad: wp.array2d[float],
    precond: wp.array2d[float],
    direction: wp.array2d[float],
    norm2: wp.array[float],
    old_grad: wp.array2d[float],
    old_precond: wp.array2d[float],
    done: wp.array[bool],
    active: wp.array[int],
):
    w, lane = wp.tid()
    sq = float(0.0)
    work = float(0.0)
    for i in range(lane, width, wp.block_dim()):
        g, z = grad[w, i], precond[w, i]
        direction[w, i] = -z
        old_grad[w, i] = g
        old_precond[w, i] = z
        sq += z * z
        work += g * z
    sum_sq = wp.tile_reduce(wp.add, wp.tile(sq, preserve_type=True))[0]
    sum_work = wp.tile_reduce(wp.add, wp.tile(work, preserve_type=True))[0]
    if lane == 0:
        norm2[w] = sum_sq
        if (
            not done[w]
            and wp.max(0.0, 0.5 * scale[w] * sum_work)
            < tolerance[w % tolerance.shape[0]]
        ):
            done[w] = True
            wp.atomic_sub(active, 0, 1)


def initialize_cg(m, d, ctx, nsolving):
    wp.launch_tiled(
        _cg_seed,
        dim=d.nworld,
        inputs=[m.nv, m.opt.tolerance, ctx.inertia_scale, ctx.grad, ctx.Mgrad],
        outputs=[
            ctx.search,
            ctx.search_dot,
            ctx.prev_grad,
            ctx.prev_Mgrad,
            ctx.done,
            nsolving,
        ],
        block_dim=m.block_dim.solve_init_search_cg,
        device=d.qacc.device,
    )


@wp.kernel(enable_backward=False)
def _recover(
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    g: wp.array2d[float],
    scale: wp.array[float],
    reaction: wp.array2d[float],
):
    w, i = wp.tid()
    reaction[w, i] = (ma[w, i] - smooth[w, i]) - scale[w] * g[w, i]


def recover_incremental_force(m, d, ctx):
    wp.launch(
        _recover,
        (d.nworld, m.nv),
        inputs=[d.efc.Ma, d.qfrc_smooth, ctx.grad, ctx.grad_scale],
        outputs=[d.qfrc_constraint],
        device=d.qacc.device,
    )


def solve(m, d, ctx, *, kinematic=None, blocks=None):
    """Initialize and iterate one full-coordinate solve; no host device-count reads.

    ``kinematic`` selects the movable-inertia convergence scale (see
    initialize_context); ``blocks`` is a block_solve workspace.
    """
    # a rigid solver context starts each solve with zero gradient padding and
    # no exhausted line search; a reused context must start the same way.
    ctx.grad.zero_()
    ctx.ls_exhausted.zero_()
    initialize_acceleration(m, d)
    initialize_context(m, d, ctx, kinematic)
    update_gradient(m, d, ctx, blocks)

    incremental = m.opt.solver == SolverType.NEWTON and m.opt.cone != ConeType.ELLIPTIC
    if incremental:
        ctx.search_unchanged.zero_()
    active = wp.full(1, d.nworld, dtype=int, device=d.qacc.device)
    if m.opt.solver == SolverType.CG:
        initialize_cg(m, d, ctx, active)

    args = dict(m=m, d=d, ctx=ctx, nsolving=active, blocks=blocks)
    if m.opt.graph_conditional and m.opt.iterations != 0:
        wp.capture_while(active, while_body=iteration, **args)
    else:
        for _ in range(m.opt.iterations):
            iteration(**args)
    if incremental:
        recover_incremental_force(m, d, ctx)
