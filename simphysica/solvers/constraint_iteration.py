# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""One full-space forward solver iteration, following the rigid solver.

The enclosing solve owns warm start, initial direction, iteration budget/graph
loop, final incremental force recovery and no-slip. Line search, row update,
gradient and Newton direction are the local stages.
"""

import warp as wp

from .rigid_types import MINVAL, ConeType, OverflowType, SolverType


@wp.func
def _finish_world(
    w: int,
    stop: bool,
    budget: int,
    warn: int,
    iterations: wp.array[int],
    overflow: wp.array[int],
    done: wp.array[bool],
    active: wp.array[int],
):
    used = iterations[w] + 1
    iterations[w] = used
    if stop or used == budget:
        if not stop:
            overflow[w] = overflow[w] | OverflowType.ITERATIONS
            if warn & OverflowType.ITERATIONS:
                wp.printf(
                    "solver iterations limit reached - please increase iterations beyond %u\n",
                    budget,
                )
        done[w] = True
        wp.atomic_sub(active, 0, 1)


@wp.func
def _small_step(
    alpha: float, improvement: float, grad2: float, scale: float, tol: float
):
    gain = scale * improvement
    return alpha == 0.0 or (gain > 0.0 and gain < tol) or scale * wp.sqrt(grad2) < tol


@wp.kernel(enable_backward=False)
def _newton_finish(
    budget: int,
    warn: int,
    tolerance: wp.array[float],
    scale: wp.array[float],
    improvement: wp.array[float],
    grad2: wp.array[float],
    decrement: wp.array[float],
    alpha: wp.array[float],
    iterations: wp.array[int],
    overflow: wp.array[int],
    done: wp.array[bool],
    active: wp.array[int],
):
    w = wp.tid()
    if not done[w]:
        tol = tolerance[w % tolerance.shape[0]]
        stop = _small_step(alpha[w], improvement[w], grad2[w], scale[w], tol)
        stop = stop or scale[w] * 0.5 * decrement[w] < tol
        _finish_world(w, stop, budget, warn, iterations, overflow, done, active)


@wp.kernel(module="unique", enable_backward=False)
def _cg_finish(
    width: int,
    budget: int,
    warn: int,
    tolerance: wp.array[float],
    scale: wp.array[float],
    grad: wp.array2d[float],
    precond: wp.array2d[float],
    previous: wp.array2d[float],
    previous_precond: wp.array2d[float],
    improvement: wp.array[float],
    grad2: wp.array[float],
    alpha: wp.array[float],
    beta: wp.array[float],
    iterations: wp.array[int],
    overflow: wp.array[int],
    done: wp.array[bool],
    active: wp.array[int],
):
    w, lane = wp.tid()
    if done[w]:
        return
    # Preconditioned Polak-Ribiere+, reduced in the configured tile order.
    sums = wp.vec2()
    for i in range(lane, width, wp.block_dim()):
        old = previous_precond[w, i]
        sums += wp.vec2(grad[w, i] * (precond[w, i] - old), previous[w, i] * old)
    pair = wp.tile_reduce(wp.add, wp.tile(sums, preserve_type=True))[0]
    if lane == 0:
        beta[w] = wp.max(0.0, pair[0] / wp.max(MINVAL, pair[1]))
        tol = tolerance[w % tolerance.shape[0]]
        stop = _small_step(alpha[w], improvement[w], grad2[w], scale[w], tol)
        _finish_world(w, stop, budget, warn, iterations, overflow, done, active)


@wp.kernel(module="unique", enable_backward=False)
def _cg_direction(
    width: int,
    done: wp.array[bool],
    beta: wp.array[float],
    grad: wp.array2d[float],
    precond: wp.array2d[float],
    direction: wp.array2d[float],
    norm2: wp.array[float],
    previous: wp.array2d[float],
    previous_precond: wp.array2d[float],
):
    w, lane = wp.tid()
    if done[w]:
        return
    part = float(0.0)
    for i in range(lane, width, wp.block_dim()):
        z = precond[w, i]
        value = -z + beta[w] * direction[w, i]
        direction[w, i] = value
        previous[w, i] = grad[w, i]
        previous_precond[w, i] = z
        part += value * value
    total = wp.tile_reduce(wp.add, wp.tile(part, preserve_type=True))[0]
    if lane == 0:
        norm2[w] = total


def finish_iteration(m, d, ctx, nsolving):
    """Update iteration counts and convergence, then advance live CG directions."""
    common = [
        m.opt.iterations,
        int(m.opt.warn_overflow),
        m.opt.tolerance,
        ctx.inertia_scale,
    ]
    progress = [ctx.improvement, ctx.grad_dot]
    control = [d.solver_niter, d.overflow, ctx.done, nsolving]
    options = dict(dim=d.nworld, device=ctx.done.device)
    if m.opt.solver == SolverType.CG:
        wp.launch_tiled(
            _cg_finish,
            inputs=[
                m.nv,
                *common,
                ctx.grad,
                ctx.Mgrad,
                ctx.prev_grad,
                ctx.prev_Mgrad,
                *progress,
                ctx.alpha,
                ctx.beta,
                *control,
            ],
            block_dim=m.block_dim.solve_beta_accumulate,
            **options,
        )
        wp.launch_tiled(
            _cg_direction,
            inputs=[
                m.nv,
                ctx.done,
                ctx.beta,
                ctx.grad,
                ctx.Mgrad,
                ctx.search,
                ctx.search_dot,
                ctx.prev_grad,
                ctx.prev_Mgrad,
            ],
            block_dim=m.block_dim.solve_search_update_cg,
            **options,
        )
    else:
        wp.launch(
            _newton_finish,
            inputs=[*common, *progress, ctx.newton_decrement, ctx.alpha, *control],
            **options,
        )


def iteration(m, d, ctx, nsolving, blocks=None):
    """Callback for both the static iteration loop and wp.capture_while."""
    from .constraint_gradient import (
        update_gradient,
        update_incremental_newton_gradient,
    )
    from .constraint_linesearch import linesearch
    from .constraint_projection import update_constraint

    linesearch(m, d, ctx)
    incremental = m.opt.solver == SolverType.NEWTON and m.opt.cone != ConeType.ELLIPTIC
    if incremental:
        ctx.quad_changed_count.zero_()
        ctx.state_changed_count.zero_()
    update_constraint(m, d, ctx, track_changes=incremental, stable_fast=incremental)
    if incremental:
        update_incremental_newton_gradient(m, d, ctx, stable_fast=True)
    else:
        update_gradient(m, d, ctx, blocks)
    finish_iteration(m, d, ctx, nsolving)
