# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Upper Cholesky direction solve for full-space Newton systems.

the rigid solver reserves a border column for every compiled Newton model
above 32 DOFs (round n+1 up to 16, including when n is a multiple of 16).
Its last padding column is an augmented RHS, with a 1e30 bottom-right pivot.
Keep that representation for later solves with the same active quadratic rows.
With a tree-partition workspace (``block_solve``) small components are
solved first; worlds with an oversized component use the bordered solve.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

from functools import lru_cache

import warp as wp

from .rigid_types import ConeType


@wp.func
def _metrics(g: float, x: float):
    return wp.vec2(x * x, g * x)


@lru_cache(maxsize=32)
def _small(n):
    @wp.kernel(module="unique", enable_backward=False)
    def solve(
        h: wp.array3d[float],
        grad: wp.array2d[float],
        done: wp.array[bool],
        changes: wp.array[int],
        skip: bool,
        search: wp.array2d[float],
        norm2: wp.array[float],
        decrement: wp.array[float],
    ):
        w = wp.tid()
        if done[w] or (skip and changes[w] == 0):
            return
        a = wp.tile_load(h[w], shape=(n, n))
        g = wp.tile_load(grad[w], shape=n)
        wp.tile_cholesky_inplace(a, fill_mode="upper")
        x = wp.tile_cholesky_solve(a, g, fill_mode="upper")
        sums = wp.tile_reduce(wp.add, wp.tile_map(_metrics, g, x))[0]
        wp.tile_store(search[w], wp.tile_map(wp.neg, x))
        norm2[w] = sums[0]
        decrement[w] = sums[1]

    return solve


# Panels are looped at run time; only the padded RHS (shared) and the physical
# gradient/solution reduction tiles scale with the size. 1024 (64 panels, nv <=
# 1023) bounds those tiles; tests cover nv up to 576 (pad 592). Production
# peaks at nv 304 (pad 320).
_MAX_LOCAL_PAD = 1024


@lru_cache(maxsize=64)
def _bordered(n, padded):
    width = 16
    border_width = width - 1
    border = padded - width

    @wp.kernel(
        module="unique",
        enable_backward=False,
        module_options={"enable_mathdx_gemm": False},
    )
    def solve(
        extent: int,
        h: wp.array3d[float],
        grad: wp.array3d[float],
        done: wp.array[bool],
        state_changes: wp.array[int],
        quad_changes: wp.array[int],
        skip: bool,
        incremental: bool,
        u: wp.array3d[float],
        search: wp.array3d[float],
        norm2: wp.array[float],
        decrement: wp.array[float],
    ):
        w = wp.tid()
        if done[w] or (skip and state_changes[w] == 0):
            return
        reuse = incremental and quad_changes[w] == 0
        y = wp.tile_zeros(shape=(padded, 1), dtype=float, storage="shared")
        for k in range(0, extent, width):
            yk = wp.tile_view(y, shape=(width, 1), offset=(k, 0))
            gk = wp.tile_load(
                grad[w], shape=(width, 1), offset=(k, 0), storage="shared"
            )
            if reuse:
                wp.tile_assign(yk, gk)
                for j in range(0, k, width):
                    ujk = wp.tile_load(
                        u[w], shape=(width, width), offset=(j, k), storage="shared"
                    )
                    yj = wp.tile_view(y, shape=(width, 1), offset=(j, 0))
                    wp.tile_matmul(wp.tile_transpose(ujk), yj, yk, alpha=-1.0)
                ukk = wp.tile_load(
                    u[w], shape=(width, width), offset=(k, k), storage="shared"
                )
                wp.tile_lower_solve_inplace(wp.tile_transpose(ukk), yk)
            else:
                # Factor the upper block row. The last panel's RHS column is
                # transformed alongside the matrix; its solution seeds y.
                diag = wp.tile_load(
                    h[w], shape=(width, width), offset=(k, k), storage="shared"
                )
                if k == border:
                    wp.tile_assign(
                        diag,
                        wp.tile_view(gk, shape=(border_width, 1), offset=(0, 0)),
                        offset=(0, width - 1),
                    )
                    diag[width - 1, width - 1] = 1.0e30
                for j in range(0, k, width):
                    ujk = wp.tile_load(
                        u[w], shape=(width, width), offset=(j, k), storage="shared"
                    )
                    wp.tile_matmul(wp.tile_transpose(ujk), ujk, diag, alpha=-1.0)
                wp.tile_cholesky_inplace(diag, fill_mode="upper")
                wp.tile_store(u[w], diag, offset=(k, k))
                if k == border:
                    wp.tile_assign(
                        y,
                        wp.tile_view(
                            diag, shape=(border_width, 1), offset=(0, width - 1)
                        ),
                        offset=(k, 0),
                    )
                for i in range(k + width, extent, width):
                    panel = wp.tile_load(
                        h[w], shape=(width, width), offset=(k, i), storage="shared"
                    )
                    if i == border:
                        wp.tile_assign(panel, gk, offset=(0, width - 1))
                    for j in range(0, k, width):
                        ujk = wp.tile_load(
                            u[w], shape=(width, width), offset=(j, k), storage="shared"
                        )
                        uji = wp.tile_load(
                            u[w], shape=(width, width), offset=(j, i), storage="shared"
                        )
                        wp.tile_matmul(wp.tile_transpose(ujk), uji, panel, alpha=-1.0)
                    wp.tile_lower_solve_inplace(wp.tile_transpose(diag), panel)
                    wp.tile_store(u[w], panel, offset=(k, i))
                    if i == border:
                        wp.tile_assign(
                            yk,
                            wp.tile_view(
                                panel, shape=(width, 1), offset=(0, width - 1)
                            ),
                        )
        # Solve U x = y. Only physical components are published and reduced.
        for k in range(extent - width, -1, -width):
            yk = wp.tile_view(y, shape=(width, 1), offset=(k, 0))
            for j in range(k + width, extent, width):
                ukj = wp.tile_load(
                    u[w], shape=(width, width), offset=(k, j), storage="shared"
                )
                xj = wp.tile_view(y, shape=(width, 1), offset=(j, 0))
                wp.tile_matmul(ukj, xj, yk, alpha=-1.0)
            ukk = wp.tile_load(
                u[w], shape=(width, width), offset=(k, k), storage="shared"
            )
            wp.tile_upper_solve_inplace(ukk, yk)
        x = wp.tile_view(y, shape=(n, 1), offset=(0, 0))
        g = wp.tile_load(grad[w], shape=(n, 1))
        sums = wp.tile_reduce(wp.add, wp.tile_map(_metrics, g, x))[0]
        wp.tile_store(search[w], wp.tile_map(wp.neg, x))
        norm2[w] = sums[0]
        decrement[w] = sums[1]

    return solve


def supports_direction(m):
    """Whether factor_direction covers this compiled Newton layout locally."""
    n = m.nv
    return 0 <= n <= 32 or (
        m.nv_pad == (n // 16 + 1) * 16 and m.nv_pad <= _MAX_LOCAL_PAD
    )


def factor_direction(m, d, ctx, skip_unchanged=False, skip_noflip=False, blocks=None):
    """Publish -H^-1 g and its Newton decrement. Never rescale stored g.

    ``blocks`` (block_solve) first solves elliptic worlds that split
    into small exact tree components.
    """
    n = m.nv
    if n == 0:
        return
    if not supports_direction(m):
        raise NotImplementedError(
            f"local Newton direction solve supports nv_pad <= {_MAX_LOCAL_PAD}, "
            f"got nv {n} (nv_pad {m.nv_pad})"
        )
    changes = ctx.state_changed_count if skip_noflip else d.nefc
    opts = dict(dim=d.nworld, device=ctx.h.device)
    if n <= 32:
        wp.launch_tiled(
            _small(n),
            inputs=[ctx.h, ctx.grad, ctx.done, changes, skip_noflip],
            outputs=[ctx.search, ctx.search_dot, ctx.newton_decrement],
            block_dim=m.block_dim.update_gradient_cholesky,
            **opts,
        )
        return
    done = ctx.done
    if blocks is not None and m.opt.cone == ConeType.ELLIPTIC:
        # Elliptic Newton is never incremental, so hfactor is never reused:
        # worlds that split into small exact components skip the full factor.
        done = blocks.solve(ctx)
    grad = ctx.grad.reshape((d.nworld, m.nv_pad, 1))
    search = ctx.search.reshape((d.nworld, n, 1))
    wp.launch_tiled(
        _bordered(n, m.nv_pad),
        inputs=[
            m.nv_pad,
            ctx.h,
            grad,
            done,
            changes,
            ctx.quad_changed_count if skip_unchanged else d.nefc,
            skip_noflip if skip_unchanged else False,
            skip_unchanged,
        ],
        outputs=[ctx.hfactor, search, ctx.search_dot, ctx.newton_decrement],
        block_dim=m.block_dim.update_gradient_cholesky_blocked,
        **opts,
    )
