# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Factor, solve and multiply the packed inertia matrix (the rigid solver layout).

Storage contract: the rigid solver ``smooth._factor_solve_blocks`` (see
LICENSE.MuJoCo-Warp). Compact blocks use qLDiagInv, other small/dense blocks
the row-major upper Cholesky factor in the qLD prefix, and sparse trees the
L' D L factor in its CSR tail. The local kernels overwrite only the fields
defined for each block; subsequent constraint solves use the same factors.

Sparse trees: the compiled triples (ancestor, descendant, CSR address) are
grouped by ancestor depth. At each depth a descendant has just one such
ancestor. Assign one thread per target row, retaining the compiled order among
contributions with a common target. This avoids atomics and per-step snapshot
buffers.

The full-coordinate product uses the compiler's per-row gather map, which
references both halves of the symmetric matrix in the same packed storage; no
dense matrix or mirrored values are materialized.
"""

from functools import lru_cache

import numpy as np
import warp as wp

from .rigid_types import (
    M_BLOCK_DENSE_MAX,
    M_BLOCK_SCALAR_MAX,
    Q_LD_BLOCK_COMPACT,
    Q_LD_BLOCK_SPARSE,
)


@wp.kernel(enable_backward=False)
def _copy_mass(tail: int, mass: wp.array2d[float], factors: wp.array2d[float]):
    w, k = wp.tid()
    factors[w, tail + k] = mass[w, k]


@wp.kernel(enable_backward=False)
def _seed_rhs(layout: wp.array[int], rhs: wp.array2d[float], x: wp.array2d[float]):
    w, i = wp.tid()
    if layout[i] == Q_LD_BLOCK_SPARSE:
        x[w, i] = rhs[w, i]


@wp.kernel(enable_backward=False)
def _reduce(
    tail: int,
    first: wp.array[int],
    width: wp.array[int],
    edges: wp.array[wp.vec3i],
    groups: wp.array[int],
    factors: wp.array2d[float],
    x: wp.array2d[float],
):
    w, group = wp.tid()
    begin = groups[group]
    i = edges[begin][0]
    dst = tail + first[i]
    b = x[w, i]
    for p in range(begin, groups[group + 1]):
        edge = edges[p]
        k = edge[1]
        src = tail + first[k]
        slot = tail + edge[2]
        weight = factors[w, slot] / factors[w, src + width[k] - 1]
        # Ancestor columns are the prefix of each descendant CSR row. The
        # last source read is the edge itself, before its multiplier is stored.
        for c in range(width[i]):
            factors[w, dst + c] = factors[w, dst + c] - factors[w, src + c] * weight
        factors[w, slot] = weight
        b -= weight * x[w, k]
    x[w, i] = b


@wp.kernel(enable_backward=False)
def _diagonal(
    tail: int,
    first: wp.array[int],
    width: wp.array[int],
    layout: wp.array[int],
    factors: wp.array2d[float],
    inverse: wp.array2d[float],
    x: wp.array2d[float],
):
    w, i = wp.tid()
    d = 1.0 / factors[w, tail + first[i] + width[i] - 1]
    # In a mixed model the reference publishes this field even for dense DOFs.
    inverse[w, i] = d
    if layout[i] == Q_LD_BLOCK_SPARSE:
        x[w, i] = x[w, i] * d


@wp.kernel(enable_backward=False)
def _descend(
    tail: int,
    edges: wp.array[wp.vec3i],
    factors: wp.array2d[float],
    x: wp.array2d[float],
):
    w, p = wp.tid()
    edge = edges[p]
    x[w, edge[1]] = x[w, edge[1]] - factors[w, tail + edge[2]] * x[w, edge[0]]


def prepare_sparse(model):
    """Compile stable row groups; retain their device arrays throughout replay."""
    levels = []
    for updates in model.qLD_updates:
        triples = updates.numpy()
        if not len(triples):
            continue
        ordered = triples[np.argsort(triples[:, 0], kind="stable")]
        bounds = np.r_[0, 1 + np.flatnonzero(np.diff(ordered[:, 0])), len(ordered)]
        levels.append(
            (
                wp.array(ordered, dtype=wp.vec3i, device=updates.device),
                wp.array(bounds, dtype=int, device=updates.device),
            )
        )
    tail = model.qLD_block_total

    def factor_solve(m, d, M, L, D, x, y):
        device = M.device
        wp.launch(_copy_mass, M.shape, inputs=[tail, M], outputs=[L], device=device)
        shape = (d.nworld, m.nv)
        wp.launch(
            _seed_rhs, shape, inputs=[m.qLD_block_adr, y], outputs=[x], device=device
        )
        for edges, groups in reversed(levels):
            wp.launch(
                _reduce,
                (d.nworld, groups.size - 1),
                inputs=[tail, m.M_rowadr, m.M_rownnz, edges, groups],
                outputs=[L, x],
                device=device,
            )
        wp.launch(
            _diagonal,
            shape,
            inputs=[tail, m.M_rowadr, m.M_rownnz, m.qLD_block_adr, L],
            outputs=[D, x],
            device=device,
        )
        for edges, _ in levels:
            wp.launch(
                _descend,
                (d.nworld, edges.size),
                inputs=[tail, edges, L],
                outputs=[x],
                device=device,
            )

    return factor_solve


@wp.kernel(enable_backward=False)
def _packed_cholesky(
    size: int,
    starts: wp.array[int],
    matrix_offsets: wp.array[int],
    factor_offsets: wp.array[int],
    mass: wp.array2d[float],
    rhs: wp.array2d[float],
    factor: wp.array2d[float],
    inverse: wp.array2d[float],
    solution: wp.array2d[float],
):
    world, block = wp.tid()
    dof = starts[block]
    src = matrix_offsets[dof]
    dst = factor_offsets[dof]
    if dst == Q_LD_BLOCK_COMPACT:
        for i in range(size):
            reciprocal = 1.0 / mass[world, src + i]
            inverse[world, dof + i] = reciprocal
            solution[world, dof + i] = rhs[world, dof + i] * reciprocal
        return

    # Input lower triangle is row-packed; output upper Cholesky is row-major
    # with stride size. Its strictly lower half and inverse are untouched.
    for i in range(size):
        pivot = mass[world, src + i * (i + 1) // 2 + i]
        residual = rhs[world, dof + i]
        for k in range(i):
            u = factor[world, dst + k * size + i]
            pivot -= u * u
            residual -= u * solution[world, dof + k]
        diag = wp.sqrt(pivot)
        factor[world, dst + i * size + i] = diag
        reciprocal = 1.0 / diag
        solution[world, dof + i] = residual * reciprocal
        for j in range(i + 1, size):
            cross = mass[world, src + j * (j + 1) // 2 + i]
            for k in range(i):
                cross -= (
                    factor[world, dst + k * size + i]
                    * factor[world, dst + k * size + j]
                )
            factor[world, dst + i * size + j] = cross * reciprocal
    for rev in range(size):
        i = size - 1 - rev
        residual = solution[world, dof + i]
        for k in range(i + 1, size):
            residual -= factor[world, dst + i * size + k] * solution[world, dof + k]
        solution[world, dof + i] = residual / factor[world, dst + i * size + i]


@lru_cache(maxsize=M_BLOCK_DENSE_MAX)
def _gathered_cholesky(size):
    area = size * size

    @wp.kernel(module="unique", enable_backward=False)
    def solve(
        starts: wp.array[int],
        factor_offsets: wp.array[int],
        gather: wp.array[int],
        mass: wp.array2d[float],
        rhs: wp.array2d[float],
        factor: wp.array2d[float],
        solution: wp.array2d[float],
    ):
        world, block = wp.tid()
        dof = starts[block]
        indices = wp.tile_load(
            gather, shape=(area,), offset=(block * area,), storage="shared"
        )
        values = wp.tile_load_indexed(
            mass[world], indices, shape=(area,), storage="shared"
        )
        upper = wp.tile_reshape(values, (size, size))
        wp.tile_cholesky_inplace(upper, fill_mode="upper")
        # Unlike the packed scalar path, publish the entire in-place tile.
        wp.tile_store(
            factor[world],
            wp.tile_reshape(upper, (area,)),
            offset=(factor_offsets[dof],),
        )
        b = wp.tile_load(rhs[world], shape=(size,), offset=(dof,))
        wp.tile_store(
            solution[world],
            wp.tile_cholesky_solve(upper, b, fill_mode="upper"),
            offset=(dof,),
        )

    return solve


def prepare_inertia_blocks(model):
    """Prepare the complete pinned M_tiles layout once, before graph capture.

    The compiler groups positive-width trees: compact or row-packed triangles
    through six DOFs, otherwise gathered squares through 64, otherwise sparse.
    Empty worlds have no factor entries or solution to write.
    """
    layout = model.qLD_block_adr.numpy()
    if layout.shape != (model.nv,) or np.any(layout < Q_LD_BLOCK_COMPACT):
        raise ValueError("Invalid inertia DOF layout")
    sparse_dofs = layout == Q_LD_BLOCK_SPARSE
    covered = sparse_dofs.copy()
    row_width = model.M_rownnz.numpy()
    spans = []
    groups = []
    for tile in model.M_tiles:
        size = int(tile.size)
        starts = tile.adr.numpy()
        gathered = bool(tile.elemid.size)
        bound = M_BLOCK_DENSE_MAX if gathered else M_BLOCK_SCALAR_MAX
        if starts.ndim != 1 or not len(starts) or not 1 <= size <= bound:
            raise ValueError("Invalid inertia block width or starts")
        if gathered:
            indices = tile.elemid.numpy()
            if (
                indices.shape != (size * size * len(starts),)
                or np.any(indices < 0)
                or np.any(indices > model.nC)  # nC is the structural-zero sentinel
            ):
                raise ValueError("Invalid inertia block gather map")
        for start in starts:
            start = int(start)
            end = start + size
            if start < 0 or end > model.nv or np.any(covered[start:end]):
                raise ValueError("Invalid or overlapping inertia block DOFs")
            covered[start:end] = True
            dst = int(layout[start])
            if np.any(layout[start:end] != dst) or (gathered and dst < 0):
                raise ValueError("Invalid inertia block factor offset")
            if not gathered:
                expected = 1 if dst == Q_LD_BLOCK_COMPACT else np.arange(1, size + 1)
                if not np.all(row_width[start:end] == expected):
                    raise ValueError("Invalid packed scalar inertia rows")
            if dst >= 0:
                spans.append((dst, dst + size * size))
        groups.append((tile, _gathered_cholesky(size) if gathered else None))

    extent = 0
    for first, end in sorted(spans):
        if first != extent:
            raise ValueError("Invalid packed inertia factor ranges")
        extent = end
    if extent != model.qLD_block_total or not covered.all():
        raise ValueError("Incomplete inertia block layout")
    sparse = prepare_sparse(model) if sparse_dofs.any() else None

    def factor_solve_blocks(m, d, M, L, D, x, y):
        for tile, kernel in groups:
            shape = (d.nworld, tile.adr.size)
            if kernel is None:
                wp.launch(
                    _packed_cholesky,
                    dim=shape,
                    inputs=[tile.size, tile.adr, m.M_rowadr, m.qLD_block_adr, M, y],
                    outputs=[L, D, x],
                    device=M.device,
                    block_dim=m.block_dim.small_cholesky,
                )
            else:
                wp.launch_tiled(
                    kernel,
                    dim=shape,
                    inputs=[tile.adr, m.qLD_block_adr, tile.elemid, M, y],
                    outputs=[L, x],
                    device=M.device,
                    block_dim=m.block_dim.cholesky_factorize_solve,
                )
        if sparse is not None:
            sparse(m, d, M, L, D, x, y)

    return factor_solve_blocks


@wp.kernel(enable_backward=False)
def _small_solve(
    size: int,
    starts: wp.array[int],
    offsets: wp.array[int],
    upper: wp.array2d[float],
    inverse: wp.array2d[float],
    rhs: wp.array2d[float],
    out: wp.array2d[float],
):
    w, block = wp.tid()
    first = starts[block]
    offset = offsets[first]
    if offset == Q_LD_BLOCK_COMPACT:
        for i in range(size):
            out[w, first + i] = inverse[w, first + i] * rhs[w, first + i]
        return

    # Solve U' z = b, then U x = z; both passes can use output as workspace.
    for i in range(size):
        value = rhs[w, first + i]
        for k in range(i):
            value -= upper[w, offset + k * size + i] * out[w, first + k]
        out[w, first + i] = value / upper[w, offset + i * size + i]
    for r in range(size):
        i = size - r - 1
        value = out[w, first + i]
        for k in range(i + 1, size):
            value -= upper[w, offset + i * size + k] * out[w, first + k]
        out[w, first + i] = value / upper[w, offset + i * size + i]


@lru_cache(maxsize=M_BLOCK_DENSE_MAX)
def _dense_solve(size):
    area = size * size

    @wp.kernel(module="unique", enable_backward=False)
    def solve(
        starts: wp.array[int],
        offsets: wp.array[int],
        upper: wp.array2d[float],
        rhs: wp.array2d[float],
        out: wp.array2d[float],
    ):
        w, block = wp.tid()
        first = starts[block]
        packed = wp.tile_load(upper[w], shape=area, offset=offsets[first])
        u = wp.tile_reshape(packed, (size, size))
        b = wp.tile_load(rhs[w], shape=size, offset=first)
        wp.tile_store(
            out[w], wp.tile_cholesky_solve(u, b, fill_mode="upper"), offset=first
        )

    return solve


@wp.kernel(enable_backward=False)
def _ascend(
    tail: int,
    edges: wp.array[wp.vec3i],
    factors: wp.array2d[float],
    x: wp.array2d[float],
):
    w, p = wp.tid()
    edge = edges[p]
    # Descendants can share an ancestor at this level; their corrections add.
    wp.atomic_sub(x, w, edge[0], factors[w, tail + edge[2]] * x[w, edge[1]])


@wp.kernel(enable_backward=False)
def _scale_sparse(
    layout: wp.array[int], inverse: wp.array2d[float], x: wp.array2d[float]
):
    w, i = wp.tid()
    if layout[i] == Q_LD_BLOCK_SPARSE:
        x[w, i] *= inverse[w, i]


def solve_inertia(m, d, x, y):
    """Apply the live inertia factors to y, writing only physical DOFs of x.

    Supports disjoint buffers or x == y. The compiled tiles and sparse update
    levels are already resident on the model; no scratch or host readback is
    needed.
    """
    tail = m.qLD_block_total
    sparse = d.qLD.shape[1] > tail
    device = d.qLD.device
    for tile in m.M_tiles:
        shape = (d.nworld, tile.adr.size)
        if tile.elemid.size:
            wp.launch_tiled(
                _dense_solve(tile.size),
                dim=shape,
                inputs=[tile.adr, m.qLD_block_adr, d.qLD, y],
                outputs=[x],
                device=device,
                block_dim=m.block_dim.cholesky_solve if tile.size <= 40 else 32,
            )
        else:
            wp.launch(
                _small_solve,
                shape,
                inputs=[tile.size, tile.adr, m.qLD_block_adr, d.qLD, d.qLDiagInv, y],
                outputs=[x],
                device=device,
                block_dim=m.block_dim.small_cholesky,
            )
    if not sparse:
        return
    dofs = (d.nworld, m.nv)
    wp.launch(_seed_rhs, dofs, inputs=[m.qLD_block_adr, y], outputs=[x], device=device)
    for edges in reversed(m.qLD_updates):
        wp.launch(
            _ascend,
            (d.nworld, edges.size),
            inputs=[tail, edges, d.qLD, x],
            device=device,
        )
    wp.launch(
        _scale_sparse, dofs, inputs=[m.qLD_block_adr, d.qLDiagInv, x], device=device
    )
    for edges in m.qLD_updates:
        wp.launch(
            _descend,
            (d.nworld, edges.size),
            inputs=[tail, edges, d.qLD, x],
            device=device,
        )


@wp.kernel(enable_backward=False)
def _row_product(
    row_start: wp.array[int],
    column: wp.array[int],
    coefficient: wp.array[int],
    inertia: wp.array2d[float],
    direction: wp.array2d[float],
    skip: wp.array[bool],
    out: wp.array2d[float],
):
    world, row = wp.tid()
    if not skip[world]:
        total = float(0.0)
        for entry in range(row_start[row], row_start[row + 1]):
            total += (
                inertia[world, coefficient[entry]] * direction[world, column[entry]]
            )
        out[world, row] = total


def mul_inertia(model, data, out, direction, skip):
    """Write M @ direction in distinct output storage for unmasked worlds.

    Only physical DOFs are written. Skipped worlds retain their cached product,
    including when masks or matrix values change between CUDA graph launches.
    """
    wp.launch(
        _row_product,
        dim=(data.nworld, model.nv),
        inputs=[
            model.M_mulm_rowadr,
            model.M_mulm_col,
            model.M_mulm_madr,
            data.M,
            direction,
            skip,
        ],
        outputs=[out],
        device=out.device,
    )
