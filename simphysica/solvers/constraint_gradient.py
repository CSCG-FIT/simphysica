# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Full-space gradient refresh for the rigid solver forward solver.

CG applies the existing inertia factors. Full Newton retains the existing
Hessian continuation. Neither branch changes the physical inertia scale.
"""

import warp as wp

from .constraint_hessian import (
    solve_full_newton_direction,
    solve_incremental_newton_direction,
)
from .inertia import solve_inertia
from .rigid_types import (
    SolverType,
)


@wp.kernel(module="unique", enable_backward=False)
def _cg_gradient(
    width: int,
    done: wp.array[bool],
    ma: wp.array2d[float],
    smooth_force: wp.array2d[float],
    constraint_force: wp.array2d[float],
    grad: wp.array2d[float],
    norm2: wp.array[float],
):
    world, lane = wp.tid()
    if done[world]:
        return
    lane_sum = float(0.0)
    for dof in range(lane, width, wp.block_dim()):
        residual = (
            ma[world, dof] - smooth_force[world, dof] - constraint_force[world, dof]
        )
        grad[world, dof] = residual
        lane_sum += residual * residual
    total = wp.tile_reduce(wp.add, wp.tile(lane_sum, preserve_type=True))[0]
    if lane == 0:
        norm2[world] = total


@wp.kernel(enable_backward=False)
def _begin_newton_refresh(
    stable_fast: bool,
    changed: wp.array[int],
    alpha: wp.array[float],
    done: wp.array[bool],
    search_unchanged: wp.array[bool],
    scale: wp.array[float],
    decrement: wp.array[float],
    norm2: wp.array[float],
):
    world = wp.tid()
    reuse = stable_fast and (done[world] or changed[world] == 0)
    search_unchanged[world] = reuse
    if done[world]:
        return
    if reuse:
        # Keep the stored gradient and direction. Its effective scale is signed.
        old = scale[world]
        new = old - alpha[world]
        ratio = float(0.0)
        if old != 0.0:
            ratio = new / old
        squared = ratio * ratio
        scale[world] = new
        norm2[world] *= squared
        decrement[world] *= squared
    else:
        scale[world] = 1.0
        decrement[world] = 0.0
        norm2[world] = 0.0


@wp.kernel(enable_backward=False)
def _newton_gradient(
    done: wp.array[bool],
    reuse: wp.array[bool],
    ma: wp.array2d[float],
    smooth_force: wp.array2d[float],
    constraint_force: wp.array2d[float],
    grad: wp.array2d[float],
    norm2: wp.array[float],
):
    world, dof = wp.tid()
    if not done[world] and not reuse[world]:
        value = ma[world, dof] - smooth_force[world, dof] - constraint_force[world, dof]
        grad[world, dof] = value
        wp.atomic_add(norm2, world, value * value)


def _refresh_newton_gradient(m, d, ctx, stable_fast):
    device = ctx.grad.device
    wp.launch(
        _begin_newton_refresh,
        dim=d.nworld,
        inputs=[
            stable_fast,
            ctx.state_changed_count if stable_fast else d.nefc,
            ctx.alpha,
            ctx.done,
        ],
        outputs=[
            ctx.search_unchanged,
            ctx.grad_scale,
            ctx.newton_decrement,
            ctx.grad_dot,
        ],
        device=device,
    )
    wp.launch(
        _newton_gradient,
        dim=(d.nworld, m.nv),
        inputs=[
            ctx.done,
            ctx.search_unchanged,
            d.efc.Ma,
            d.qfrc_smooth,
            d.qfrc_constraint,
        ],
        outputs=[ctx.grad, ctx.grad_dot],
        device=device,
    )


def update_newton_gradient(m, d, ctx, blocks=None):
    _refresh_newton_gradient(m, d, ctx, False)
    solve_full_newton_direction(m, d, ctx, blocks)


def update_incremental_newton_gradient(m, d, ctx, stable_fast=False):
    _refresh_newton_gradient(m, d, ctx, stable_fast)
    solve_incremental_newton_direction(m, d, ctx, stable_fast)


def update_gradient(m, d, ctx, blocks=None):
    """Full gradient refresh with the solver's direction (CG or full Newton)."""
    if m.opt.solver == SolverType.CG:
        update_cg_gradient(m, d, ctx)
    else:
        update_newton_gradient(m, d, ctx, blocks)


def update_cg_gradient(m, d, ctx):
    """Write the live gradient and squared norm, then apply the existing factors."""
    wp.launch_tiled(
        _cg_gradient,
        dim=d.nworld,
        inputs=[m.nv, ctx.done, d.efc.Ma, d.qfrc_smooth, d.qfrc_constraint],
        outputs=[ctx.grad, ctx.grad_dot],
        block_dim=m.block_dim.update_gradient_grad,
        device=ctx.grad.device,
    )
    # Like the reference this is not done-masked: finished worlds retain grad,
    # but the corresponding Mgrad is still computed from that retained input.
    solve_inertia(m, d, ctx.Mgrad, ctx.grad)
