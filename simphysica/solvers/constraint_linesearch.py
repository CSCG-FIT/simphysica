# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Forward constraint line search, compatible with the rigid solver.

Minimize the shifted objective along a single search direction by evaluating
its piecewise quadratics and bracketing a zero directional derivative. One tile
per world reduces row contributions without host synchronization. Full-space
inertia and constraint products, candidate costs and step selection are local.
"""

import warp as wp

from .contact_math import safe_div
from .inertia import mul_inertia
from .rigid_types import (
    MAXVAL,
    ConeType,
    ConstraintType,
    OverflowType,
    SolverType,
    vec5,
)

_NOISE = 8.0 * 1.1920929e-7


@wp.kernel(enable_backward=False)
def _project_direction(
    sparse: bool,
    fused_mask: bool,
    nv: int,
    count: wp.array[int],
    done: wp.array[bool],
    skip: wp.array[bool],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    columns: wp.array3d[int],
    jac: wp.array3d[float],
    direction: wp.array2d[float],
    out: wp.array2d[float],
):
    w, r = wp.tid()
    if r >= count[w] or skip[w] or (fused_mask and done[w]):
        return
    dot = float(0.0)
    if sparse:
        first = starts[w, r]
        for k in range(first, first + widths[w, r]):
            dot += jac[w, 0, k] * direction[w, columns[w, 0, k]]
    else:
        for j in range(nv):
            dot += jac[w, r, j] * direction[w, j]
    out[w, r] = dot


@wp.func
def _loss(x: float, f: float, threshold: float, d: float):
    if x <= -threshold:
        return f * (-0.5 * threshold - x)
    if x >= threshold:
        return f * (-0.5 * threshold + x)
    return 0.5 * d * x * x


@wp.func
def _row(
    alpha: float,
    friction: bool,
    initial: float,
    ray: float,
    d: float,
    f: float,
    at_origin: bool,
):
    x = initial + alpha * ray
    curvature = ray * (ray * d)
    if friction:
        radius = safe_div(f, d)
        cost = _loss(x, f, radius, d)
        if not at_origin:
            cost -= _loss(initial, f, radius, d)
        if x <= -radius:
            return wp.vec3(cost, -f * ray, 0.0)
        if x >= radius:
            return wp.vec3(cost, f * ray, 0.0)
        return wp.vec3(cost, (ray * d) * x, curvature)
    at_zero = 0.5 * d * initial * initial
    base_cost = wp.where(initial < 0.0, at_zero, 0.0)
    if at_origin:
        if initial < 0.0:
            return wp.vec3(base_cost, (ray * d) * initial, curvature)
        return wp.vec3()
    if x >= 0.0:
        return wp.vec3(-base_cost, 0.0, 0.0)
    # Evaluate delta directly so tiny accepted steps do not subtract two large costs.
    slope0 = (ray * d) * initial
    grad_delta = alpha * curvature
    return wp.vec3(
        alpha * (slope0 + 0.5 * grad_delta) + (at_zero - base_cost),
        slope0 + grad_delta,
        curvature,
    )


@wp.struct
class _Cone:
    enabled: bool
    ratio: wp.array[float]
    typ: wp.array2d[int]
    cid: wp.array2d[int]
    addr: wp.array2d[int]
    friction: wp.array[vec5]
    quad: wp.array2d[wp.vec3]


@wp.kernel(enable_backward=False)
def _cone_coefficients(
    cone: _Cone,
    dims: wp.array[int],
    nacon: wp.array[int],
    count: wp.array[int],
    done: wp.array[bool],
    residual: wp.array2d[float],
    ray: wp.array2d[float],
    stiffness: wp.array2d[float],
):
    w, r = wp.tid()
    if done[w] or r >= count[w] or cone.typ[w, r] != ConstraintType.CONTACT_ELLIPTIC:
        return
    c = cone.cid[w, r]
    if c < 0 or c >= nacon[0] or cone.addr[c, 0] != r:
        return
    mu = cone.friction[c][0] * cone.ratio[w % cone.ratio.shape[0]]
    u, v, d = residual[w, r], ray[w, r], stiffness[w, r]
    poly = wp.vec3(0.5 * u * u * d, (v * d) * u, 0.5 * v * (v * d))
    tangents = wp.vec3()
    for k in range(1, dims[c]):
        j = cone.addr[c, k]
        if j >= 0:
            uj, vj, dj = residual[w, j], ray[w, j], stiffness[w, j]
            poly += wp.vec3(0.5 * uj * (dj * uj), vj * (dj * uj), 0.5 * vj * dj * vj)
            a, b = uj * cone.friction[c][k - 1], vj * cone.friction[c][k - 1]
            tangents += wp.vec3(a * a, a * b, b * b)
    # Three mapped slots describe the complete cone even for condim 4 or 6.
    cone.quad[w, r] = poly
    cone.quad[w, cone.addr[c, 1]] = wp.vec3(u * mu, v * mu, tangents[0])
    cone.quad[w, cone.addr[c, 2]] = wp.vec3(
        tangents[1], tangents[2], d / (mu * mu * (1.0 + mu * mu))
    )


@wp.func
def _cone_zone(n: float, t: float, mu: float):
    if n >= mu * t:
        return 0
    if mu * n + t <= 0.0:
        return 2
    return 1


@wp.func
def _cone_row(cone: _Cone, w: int, r: int, alpha: float, origin: bool):
    c = cone.cid[w, r]
    if r != cone.addr[c, 0]:
        return wp.vec3()
    poly = cone.quad[w, r]
    axis = cone.quad[w, cone.addr[c, 1]]
    gram = cone.quad[w, cone.addr[c, 2]]
    mu = cone.friction[c][0] * cone.ratio[w % cone.ratio.shape[0]]
    t0 = wp.sqrt(wp.max(0.0, axis[2]))
    zone0 = _cone_zone(axis[0], t0, mu)
    gap0 = axis[0] - mu * t0
    scale = gram[2]
    base = float(0.0)
    if zone0 == 2:
        base = poly[0]
    elif zone0 == 1:
        base = 0.5 * scale * gap0 * gap0
    n = axis[0] + alpha * axis[1]
    change2 = alpha * (2.0 * gram[0] + alpha * gram[1])
    t2 = wp.max(axis[2] + change2, 0.0)
    t = wp.sqrt(t2)
    zone = _cone_zone(n, t, mu)
    trial = alpha * poly[2]
    shift = alpha * (trial + poly[1])
    if zone == 0:
        return wp.vec3(-base, 0.0, 0.0)
    if zone == 2:
        cost = shift
        if origin:
            cost = base
        elif zone0 == 0:
            cost = 0.5 * scale * (1.0 + mu * mu) * (n * n + t2)
        elif zone0 == 1:
            boundary = mu * axis[0] + t0
            cost += 0.5 * scale * boundary * boundary
        return wp.vec3(cost, poly[1] + 2.0 * trial, 2.0 * poly[2])
    inv_t = 1.0 / t
    slope = (gram[0] + alpha * gram[1]) * inv_t
    bend = (gram[1] - slope * slope) * inv_t
    gap = n - mu * t
    speed = axis[1] - mu * slope
    cost = 0.5 * scale * gap * gap
    if origin:
        cost = base
    elif zone0 == 1:
        # Rationalized norm difference retains changes below one ulp of t0.
        dg = alpha * axis[1] - mu * (change2 / (t + t0))
        cost = 0.5 * scale * dg * (2.0 * gap0 + dg)
    elif zone0 == 2:
        boundary = mu * n + t
        cost = shift - 0.5 * scale * boundary * boundary
    return wp.vec3(cost, scale * gap * speed, scale * (speed * speed - mu * gap * bend))


@wp.func
def _sum_rows(
    cone: _Cone,
    w: int,
    lane: int,
    first: int,
    friction_end: int,
    end: int,
    alpha: float,
    at_origin: bool,
    residual: wp.array2d[float],
    jv: wp.array2d[float],
    stiffness: wp.array2d[float],
    loss: wp.array2d[float],
):
    total = wp.vec3()
    for i in range(first + lane, end, wp.block_dim()):
        if (
            cone.enabled
            and i >= friction_end
            and cone.typ[w, i] == ConstraintType.CONTACT_ELLIPTIC
        ):
            total += _cone_row(cone, w, i, alpha, at_origin)
        else:
            total += _row(
                alpha,
                i < friction_end,
                residual[w, i],
                jv[w, i],
                stiffness[w, i],
                loss[w, i],
                at_origin,
            )
    return wp.tile_reduce(wp.add, wp.tile(total, preserve_type=True))[0]


@wp.func
def _point(a: float, quad: wp.vec2, rows: wp.vec3):
    aq = a * quad[1]
    return wp.vec4(
        a * aq + a * quad[0] + rows[0],
        2.0 * aq + quad[0] + rows[1],
        2.0 * quad[1] + rows[2],
        a,
    )


@wp.func
def _closer(end: wp.vec4, trial: wp.vec4):
    return (end[1] < trial[1] and trial[1] < 0.0) or (
        end[1] > trial[1] and trial[1] > 0.0
    )


@wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
def _select(
    cone: _Cone,
    nv: int,
    cap: int,
    budget: int,
    incr: bool,
    warn: bool,
    ne: wp.array[int],
    nf: wp.array[int],
    count: wp.array[int],
    done: wp.array[bool],
    stiffness: wp.array2d[float],
    loss: wp.array2d[float],
    smooth: wp.array2d[float],
    direction: wp.array2d[float],
    norm2: wp.array[float],
    mv: wp.array2d[float],
    jv: wp.array2d[float],
    scale: wp.array[float],
    tol: wp.array[float],
    ls_tol: wp.array[float],
    acc: wp.array2d[float],
    ma: wp.array2d[float],
    residual: wp.array2d[float],
    alpha: wp.array[float],
    improvement: wp.array[float],
    exhausted: wp.array[bool],
    overflow: wp.array[int],
):
    w, lane = wp.tid()
    if done[w]:
        return
    first = ne[w]
    friction_end = first + nf[w]
    n = wp.min(cap, count[w])
    local = wp.vec2()
    for j in range(lane, nv, wp.block_dim()):
        local += wp.vec2(
            direction[w, j] * (ma[w, j] - smooth[w, j]),
            0.5 * direction[w, j] * mv[w, j],
        )
    for r in range(lane, first, wp.block_dim()):
        jv_d = jv[w, r] * stiffness[w, r]
        local += wp.vec2(jv_d * residual[w, r], 0.5 * jv[w, r] * jv_d)
    quad = wp.tile_reduce(wp.add, wp.tile(local, preserve_type=True))[0]
    origin_rows = _sum_rows(
        cone, w, lane, first, friction_end, n, 0.0, True, residual, jv, stiffness, loss
    )
    origin = wp.vec4(0.0, quad[0] + origin_rows[1], 2.0 * quad[1] + origin_rows[2], 0.0)
    gross_slope = wp.sqrt(
        2.0 * wp.max(origin_rows[0], 0.0) * wp.max(origin_rows[2], 0.0)
    ) + wp.abs(quad[0])
    gtol = wp.max(
        tol[w % tol.shape[0]]
        * ls_tol[w % ls_tol.shape[0]]
        * wp.sqrt(norm2[w])
        / scale[w],
        1.0e-6,
    )
    accept_tol = wp.max(gtol, _NOISE * gross_slope)
    finished = wp.abs(origin[1]) < _NOISE * gross_slope
    step = float(0.0)
    gain = float(0.0)
    if not finished:
        a = -safe_div(origin[1], origin[2])
        trial = _point(
            a,
            quad,
            _sum_rows(
                cone,
                w,
                lane,
                first,
                friction_end,
                n,
                a,
                False,
                residual,
                jv,
                stiffness,
                loss,
            ),
        )
        if wp.abs(trial[1]) < accept_tol and trial[0] < 0.0:
            step = a
            gain = -trial[0]
            finished = True
        else:
            lo = wp.where(trial[1] < origin[1], trial, origin)
            hi = wp.where(trial[1] < origin[1], origin, trial)
            for _ in range(budget):
                left = lo[3] - safe_div(lo[1], lo[2])
                right = hi[3] - safe_div(hi[1], hi[2])
                mid = 0.5 * (lo[3] + hi[3])
                lower_trial = _point(
                    left,
                    quad,
                    _sum_rows(
                        cone,
                        w,
                        lane,
                        first,
                        friction_end,
                        n,
                        left,
                        False,
                        residual,
                        jv,
                        stiffness,
                        loss,
                    ),
                )
                upper_trial = _point(
                    right,
                    quad,
                    _sum_rows(
                        cone,
                        w,
                        lane,
                        first,
                        friction_end,
                        n,
                        right,
                        False,
                        residual,
                        jv,
                        stiffness,
                        loss,
                    ),
                )
                mid_trial = _point(
                    mid,
                    quad,
                    _sum_rows(
                        cone,
                        w,
                        lane,
                        first,
                        friction_end,
                        n,
                        mid,
                        False,
                        residual,
                        jv,
                        stiffness,
                        loss,
                    ),
                )
                best = wp.vec4(MAXVAL, 0.0, 0.0, 0.0)
                if wp.abs(lower_trial[1]) < accept_tol and lower_trial[0] < 0.0:
                    best = lower_trial
                if (
                    wp.abs(upper_trial[1]) < accept_tol
                    and upper_trial[0] < 0.0
                    and upper_trial[0] < best[0]
                ):
                    best = upper_trial
                if (
                    wp.abs(mid_trial[1]) < accept_tol
                    and mid_trial[0] < 0.0
                    and mid_trial[0] < best[0]
                ):
                    best = mid_trial
                unchanged = True
                if best[0] < 0.0:
                    lo = best
                    hi = best
                    finished = True
                else:
                    if _closer(lo, lower_trial):
                        lo = lower_trial
                        unchanged = False
                    if _closer(lo, mid_trial):
                        lo = mid_trial
                        unchanged = False
                    if _closer(lo, upper_trial):
                        lo = upper_trial
                        unchanged = False
                    if _closer(hi, upper_trial) or (
                        hi[1] < 0.0 and upper_trial[1] > 0.0
                    ):
                        hi = upper_trial
                        unchanged = False
                    if _closer(hi, mid_trial):
                        hi = mid_trial
                        unchanged = False
                    if _closer(hi, lower_trial):
                        hi = lower_trial
                        unchanged = False
                if lo[0] < 0.0 or hi[0] < 0.0:
                    best = wp.where(lo[0] < hi[0], lo, hi)
                    step = best[3]
                    gain = -best[0]
                if (
                    finished
                    or unchanged
                    or (lo[0] < 0.0 and -gtol < lo[1] and lo[1] < 0.0)
                    or (hi[0] < 0.0 and 0.0 < hi[1] and hi[1] < gtol)
                ):
                    finished = True
                    break
    for j in range(lane, nv, wp.block_dim()):
        acc[w, j] += step * direction[w, j]
        ma[w, j] += step * mv[w, j]
    for r in range(lane, n, wp.block_dim()):
        residual[w, r] += step * jv[w, r]
    if lane == 0:
        alpha[w] = step
        improvement[w] = gain
        if incr:
            exhausted[w] = wp.abs(step) < _NOISE * wp.max(
                1.0, safe_div(gross_slope, origin[2])
            )
        if not finished:
            if warn:
                wp.printf("linesearch iterations limit reached (budget %d)\n", budget)
            wp.atomic_or(overflow, w, int(OverflowType.LS_ITERATIONS))


def linesearch(m, d, ctx):
    """Rebuild live ray products, select alpha and advance the active worlds."""
    cone = _Cone()
    cone.enabled = m.opt.cone == ConeType.ELLIPTIC
    cone.typ, cone.cid, cone.addr = d.efc.type, d.efc.id, d.contact.efc_address
    cone.friction, cone.ratio, cone.quad = (
        d.contact.friction,
        m.opt.impratio_invsqrt,
        ctx.quad,
    )
    incremental = not cone.enabled and m.opt.solver == SolverType.NEWTON
    skip = ctx.search_unchanged if incremental else ctx.done
    mul_inertia(m, d, ctx.mv, ctx.search, skip)
    wp.launch(
        _project_direction,
        (d.nworld, d.njmax),
        inputs=[
            m.is_sparse,
            m.nv <= 50 and not m.is_sparse,
            m.nv,
            d.nefc,
            ctx.done,
            skip,
            d.efc.J_rowadr,
            d.efc.J_rownnz,
            d.efc.J_colind,
            d.efc.J,
            ctx.search,
        ],
        outputs=[ctx.jv],
        device=d.qacc.device,
    )
    if cone.enabled:
        wp.launch(
            _cone_coefficients,
            (d.nworld, d.njmax),
            inputs=[
                cone,
                d.contact.dim,
                d.nacon,
                d.nefc,
                ctx.done,
                ctx.Jaref,
                ctx.jv,
                d.efc.D,
            ],
            device=d.qacc.device,
        )
    wp.launch_tiled(
        _select,
        dim=d.nworld,
        inputs=[
            cone,
            m.nv,
            d.njmax,
            m.opt.ls_iterations,
            incremental,
            bool(m.opt.warn_overflow & OverflowType.LS_ITERATIONS),
            d.ne,
            d.nf,
            d.nefc,
            ctx.done,
            d.efc.D,
            d.efc.frictionloss,
            d.qfrc_smooth,
            ctx.search,
            ctx.search_dot,
            ctx.mv,
            ctx.jv,
            ctx.inertia_scale,
            m.opt.tolerance,
            m.opt.ls_tolerance,
        ],
        outputs=[
            d.qacc,
            d.efc.Ma,
            ctx.Jaref,
            ctx.alpha,
            ctx.improvement,
            ctx.ls_exhausted,
            d.overflow,
        ],
        device=d.qacc.device,
        block_dim=m.block_dim.linesearch_iterative,
    )
