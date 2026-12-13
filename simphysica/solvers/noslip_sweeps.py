# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Sequential no-slip friction sweeps over one full-coordinate world per thread.

Numerical contract: the rigid solver solver._noslip_solve and the mju_QCQP
algorithms (see LICENSE.MuJoCo-Warp). Initial row forces and accelerations are
live iterates. Each accepted update is visible to every later row in the sweep.
"""

import warp as wp

from .rigid_types import MINVAL, ConstraintType, mat55, vec5

_EPS = wp.constant(1.0e-10)


@wp.func
def _row_error(
    w: int,
    row: int,
    sparse: bool,
    nv: int,
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    columns: wp.array3d[int],
    jac: wp.array3d[float],
    acc: wp.array2d[float],
    aref: wp.array2d[float],
):
    value = float(0.0)
    if sparse:
        start = starts[w, row]
        for p in range(start, start + widths[w, row]):
            value += jac[w, 0, p] * acc[w, columns[w, 0, p]]
    else:
        for j in range(nv):
            value += jac[w, row, j] * acc[w, j]
    return value - aref[w, row]


@wp.func
def _triangular(lower: mat55, rhs: vec5, size: int):
    x = vec5()
    for i in range(size):
        v = rhs[i]
        for j in range(i):
            v -= lower[i, j] * x[j]
        x[i] = v / lower[i, i]
    for step in range(size):
        i = size - step - 1
        v = x[i]
        for j in range(i + 1, size):
            v -= lower[j, i] * x[j]
        x[i] = v / lower[i, i]
    return x


@wp.func
def _ellipsoid(h: mat55, linear: vec5, mu: vec5, radius: float, size: int):
    # Transform anisotropic friction bounds into a ball. At dual shift s,
    # x = -(H+sI)^-1 b and the residual for Newton is x.x-radius^2.
    a = mat55()
    b = vec5()
    for i in range(size):
        b[i] = linear[i] * mu[i]
        for j in range(size):
            a[i, j] = h[i, j] * mu[i] * mu[j]
    shift = float(0.0)
    x = vec5()
    for attempt in range(20):
        metric = float(0.0)
        if size == 2:
            d0, d1 = a[0, 0] + shift, a[1, 1] + shift
            cross = a[0, 1]
            det = d0 * d1 - cross * cross
            if det < _EPS:
                return vec5(), False
            invdet = 1.0 / det
            p, q, r = d1 * invdet, -cross * invdet, d0 * invdet
            x[0] = -p * b[0] - q * b[1]
            x[1] = -q * b[0] - r * b[1]
            metric = -2.0 * (p * x[0] * x[0] + 2.0 * q * x[0] * x[1] + r * x[1] * x[1])
        elif size == 3:
            d0, d1, d2 = a[0, 0] + shift, a[1, 1] + shift, a[2, 2] + shift
            u, v, z = a[0, 1], a[0, 2], a[1, 2]
            p00, p11, p22 = d1 * d2 - z * z, d0 * d2 - v * v, d0 * d1 - u * u
            p01, p02, p12 = v * z - u * d2, u * z - v * d1, u * v - z * d0
            det = d0 * p00 + u * p01 + v * p02
            if det < _EPS:
                return vec5(), False
            invdet = 1.0 / det
            p00, p11, p22 = p00 * invdet, p11 * invdet, p22 * invdet
            p01, p02, p12 = p01 * invdet, p02 * invdet, p12 * invdet
            x[0] = -p00 * b[0] - p01 * b[1] - p02 * b[2]
            x[1] = -p01 * b[0] - p11 * b[1] - p12 * b[2]
            x[2] = -p02 * b[0] - p12 * b[1] - p22 * b[2]
            metric = -2.0 * (
                p00 * x[0] * x[0] + p11 * x[1] * x[1] + p22 * x[2] * x[2]
            ) - 4.0 * (p01 * x[0] * x[1] + p02 * x[0] * x[2] + p12 * x[1] * x[2])
        else:
            lower = a
            for j in range(size):
                pivot = a[j, j] + shift
                for k in range(j):
                    pivot -= lower[j, k] * lower[j, k]
                if pivot < _EPS:
                    return vec5(), False
                lower[j, j] = wp.sqrt(pivot)
                for i in range(j + 1, size):
                    v = a[i, j]
                    for k in range(j):
                        v -= lower[i, k] * lower[j, k]
                    lower[i, j] = v / lower[j, j]
            x = -_triangular(lower, b, size)
            metric = -2.0 * wp.dot(x, _triangular(lower, x, size))
        excess = wp.dot(x, x) - radius * radius
        if excess < _EPS:
            break
        step = -excess / metric
        if step < _EPS:
            break
        shift += step
    for i in range(size):
        x[i] = x[i] * mu[i]
    return x, shift != 0.0


@wp.func
def _edge_pair(
    w: int,
    row: int,
    nv: int,
    e0: float,
    e1: float,
    blocks: wp.array2d[vec5],
    responses: wp.array3d[float],
    loads: wp.array2d[float],
    acc: wp.array2d[float],
):
    a = wp.max(_EPS, blocks[w, row][0])
    b = blocks[w, row][1]
    c = wp.max(_EPS, blocks[w, row + 1][0])
    f, g = loads[w, row], loads[w, row + 1]
    half = 0.5 * (f + g)
    denom = a + c - b - b
    left, right = half, half
    if denom >= MINVAL:
        v0 = e0 - (a * f + b * g)
        v1 = e1 - (b * f + c * g)
        offset = -(half * (a - c) + v0 - v1) / denom
        if offset < -half:
            left, right = 0.0, 2.0 * half
        elif offset > half:
            left, right = 2.0 * half, 0.0
        else:
            left, right = half + offset, half - offset
    df, dg = left - f, right - g
    change = 0.5 * (df * (a * df + b * dg) + dg * (b * df + c * dg))
    change += df * e0 + dg * e1
    if change > _EPS:
        return 0.0
    loads[w, row] = left
    loads[w, row + 1] = right
    if df != 0.0 or dg != 0.0:
        for i in range(nv):
            acc[w, i] += df * responses[w, row, i] + dg * responses[w, row + 1, i]
    return change


@wp.func
def _tangent_block(
    w: int,
    head: int,
    n: int,
    nv: int,
    sparse: bool,
    mu: vec5,
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    columns: wp.array3d[int],
    jac: wp.array3d[float],
    aref: wp.array2d[float],
    blocks: wp.array2d[vec5],
    responses: wp.array3d[float],
    loads: wp.array2d[float],
    acc: wp.array2d[float],
):
    h = mat55()
    err, linear, old = vec5(), vec5(), vec5()
    for i in range(n):
        row = head + i + 1
        old[i] = loads[w, row]
        err[i] = _row_error(w, row, sparse, nv, starts, widths, columns, jac, acc, aref)
        h[i, i] = wp.max(_EPS, blocks[w, row][i])
        for j in range(i + 1, n):
            h[i, j] = blocks[w, row][j]
            h[j, i] = h[i, j]
    for i in range(n):
        v = err[i]
        for j in range(n):
            v -= h[i, j] * old[j]
        linear[i] = v
    normal = loads[w, head]
    force = vec5()
    if normal >= MINVAL:
        force, bound = _ellipsoid(h, linear, mu, normal, n)
        if bound:
            length2 = float(0.0)
            for i in range(n):
                scaled = force[i] / wp.where(mu[i] == 0.0, MINVAL, mu[i])
                length2 += scaled * scaled
            force *= wp.sqrt(normal * normal / wp.max(MINVAL, length2))
    delta = force - old
    change = float(0.0)
    for i in range(n):
        v = float(0.0)
        for j in range(n):
            v += h[i, j] * delta[j]
        change += 0.5 * delta[i] * v + delta[i] * err[i]
    if change > _EPS:
        return 0.0
    for i in range(n):
        loads[w, head + i + 1] = force[i]
    for j in range(nv):
        v = float(0.0)
        for i in range(n):
            v += delta[i] * responses[w, head + i + 1, j]
        acc[w, j] += v
    return change


@wp.kernel(enable_backward=False)
def _sweep(
    nv: int,
    sparse: bool,
    tolerance: wp.array[float],
    budget: int,
    counts: wp.array[int],
    mu: wp.array[vec5],
    dimension: wp.array[int],
    kinds: wp.array2d[int],
    contacts: wp.array2d[int],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    columns: wp.array3d[int],
    jac: wp.array3d[float],
    stiffness: wp.array2d[float],
    aref: wp.array2d[float],
    loss: wp.array2d[float],
    capacity: int,
    responses: wp.array3d[float],
    blocks: wp.array2d[vec5],
    scales: wp.array[float],
    iterations: wp.array[int],
    acc: wp.array2d[float],
    loads: wp.array2d[float],
):
    w = wp.tid()
    nrow = wp.min(capacity, counts[w])
    if nrow == 0:
        return
    tol = tolerance[w % tolerance.shape[0]]
    for it in range(budget):
        gain = float(0.0)
        if it == 0:
            for row in range(nrow):
                d = stiffness[w, row]
                if d > 0.0:
                    f = loads[w, row]
                    gain += 0.5 * f * f / d
        for row in range(nrow):
            kind = kinds[w, row]
            if (
                kind == ConstraintType.FRICTION_DOF
                or kind == ConstraintType.FRICTION_TENDON
            ):
                residual = _row_error(
                    w, row, sparse, nv, starts, widths, columns, jac, acc, aref
                )
                diag = wp.max(MINVAL, blocks[w, row][0])
                old = loads[w, row]
                bound = loss[w, row]
                f = wp.clamp(old - residual / diag, -bound, bound)
                diff = f - old
                gain -= 0.5 * diff * diff * diag + diff * residual
                loads[w, row] = f
                if diff != 0.0:
                    for j in range(nv):
                        acc[w, j] += diff * responses[w, row, j]
        head = int(0)
        while head < nrow:
            kind = kinds[w, head]
            if kind == ConstraintType.CONTACT_PYRAMIDAL:
                cid = contacts[w, head]
                end = head + 2 * (dimension[cid] - 1)
                if end > nrow:
                    break
                for row in range(head, end, 2):
                    e0 = _row_error(
                        w, row, sparse, nv, starts, widths, columns, jac, acc, aref
                    )
                    e1 = _row_error(
                        w, row + 1, sparse, nv, starts, widths, columns, jac, acc, aref
                    )
                    gain -= _edge_pair(
                        w, row, nv, e0, e1, blocks, responses, loads, acc
                    )
                head = end
            elif kind == ConstraintType.CONTACT_ELLIPTIC:
                cid = contacts[w, head]
                dim = dimension[cid]
                if head + dim > nrow:
                    break
                gain -= _tangent_block(
                    w,
                    head,
                    dim - 1,
                    nv,
                    sparse,
                    mu[cid],
                    starts,
                    widths,
                    columns,
                    jac,
                    aref,
                    blocks,
                    responses,
                    loads,
                    acc,
                )
                head += dim
            else:
                head += 1
        iterations[w] += 1
        if gain * scales[w] < tol:
            break


def sweep_friction(m, d, Y, A, inertia_scale, tolerance=None):
    """Apply friction-row PGS in place.

    ``tolerance`` is a per-world (or broadcast) array, by default
    ``m.opt.noslip_tolerance``; the caller may supply a rescaled one.
    """
    if tolerance is None:
        tolerance = m.opt.noslip_tolerance
    if not m.opt.noslip_iterations or not d.njmax or not m.nv:
        return
    e = d.efc
    wp.launch(
        _sweep,
        d.nworld,
        inputs=[
            m.nv,
            m.is_sparse,
            tolerance,
            m.opt.noslip_iterations,
            d.nefc,
            d.contact.friction,
            d.contact.dim,
            e.type,
            e.id,
            e.J_rowadr,
            e.J_rownnz,
            e.J_colind,
            e.J,
            e.D,
            e.aref,
            e.frictionloss,
            d.njmax,
            Y,
            A,
            inertia_scale,
        ],
        outputs=[d.solver_niter, d.qacc, e.force],
        device=d.qacc.device,
    )
