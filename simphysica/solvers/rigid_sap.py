# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Sweep-and-prune for the rigid solver rigid collision contexts.

Compilation owns the triangular eligibility table. Each world sorts its own
projected endpoints, either as one shared-memory tile (SAP_TILE) or as a
segment of a device-wide sort (SAP_SEGMENTED); an inclusive scan then
distributes only sweep-window pairs.
"""

from functools import lru_cache

import warp as wp

from .rigid_broadphase import _overlap
from .rigid_types import MAXVAL, BroadphaseType, GeomType


@lru_cache(maxsize=None)
def _tile_sort(n: int):
    @wp.kernel(module="unique", enable_backward=False)
    def sort(keys: wp.array2d[float], order: wp.array2d[int]):
        w = wp.tid()
        # One world's endpoints fit a block; sort keys with their geom ids.
        lower = wp.tile_load(keys[w], shape=n, storage="shared")
        ids = wp.tile_load(order[w], shape=n, storage="shared")
        wp.tile_sort(lower, ids)
        wp.tile_store(keys[w], lower)
        wp.tile_store(order[w], ids)

    return sort


@wp.kernel(enable_backward=False)
def _pair_bounds(
    first: wp.array[int],
    second: wp.array[int],
    margin: wp.array2d[float],
    gap: wp.array2d[float],
    inflation: wp.array2d[float],
):
    w, p = wp.tid()
    reach = margin[w % margin.shape[0], p] + gap[w % gap.shape[0], p]
    wp.atomic_max(inflation, w, first[p], reach)
    wp.atomic_max(inflation, w, second[p], reach)


@wp.kernel(enable_backward=False)
def _intervals(
    n: int,
    worlds: int,
    axis: wp.vec3,
    kind: wp.array[int],
    mesh: wp.array2d[int],
    radius: wp.array2d[float],
    margin: wp.array2d[float],
    gap: wp.array2d[float],
    pair_bound: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    keys: wp.array[float],
    upper: wp.array2d[float],
    order: wp.array[int],
    segments: wp.array[int],
):
    w, g = wp.tid()
    pos = w * n + g
    order[pos] = g
    if g == 0:
        segments[w] = pos
        if w == worlds - 1:
            segments[worlds] = worlds * n
    if (
        mesh.shape[0] > 1
        and kind[g] == GeomType.MESH
        and mesh[w % mesh.shape[0], g] < 0
    ):
        keys[pos] = MAXVAL
        upper[w, g] = -MAXVAL
        return
    center = wp.dot(xpos[w, g], axis)
    r = radius[w % radius.shape[0], g]
    if r == 0.0:
        r = MAXVAL
    reach = r + wp.max(
        margin[w % margin.shape[0], g] + gap[w % gap.shape[0], g],
        pair_bound[w % pair_bound.shape[0], g],
    )
    if wp.isnan(center):
        keys[pos] = MAXVAL
        upper[w, g] = MAXVAL
    else:
        keys[pos] = center - reach
        upper[w, g] = center + reach


@wp.kernel(enable_backward=False)
def _ranges(
    n: int,
    lower: wp.array[float],
    upper: wp.array2d[float],
    order: wp.array[int],
    work: wp.array[int],
):
    w, i = wp.tid()
    k = w * n + i
    end = upper[w, order[k]]
    lo = k + 1
    hi = (w + 1) * n
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if lower[mid] > end:
            hi = mid
        else:
            lo = mid + 1
    # 3.17 includes the first successor past the projected upper endpoint.
    # This matters for sensor pairs, which bypass the bounds test below.
    work[k] = wp.min(lo, (w + 1) * n - 1) - k


@wp.kernel(enable_backward=False)
def _sweep(
    n: int,
    stride: int,
    flags: int,
    order: wp.array[int],
    prefix: wp.array[int],
    ids: wp.array[wp.vec2i],
    kind: wp.array[int],
    mesh: wp.array2d[int],
    bounds: wp.array3d[wp.vec3],
    radii: wp.array2d[float],
    margins: wp.array2d[float],
    gaps: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    capacity: int,
    count: wp.array[int],
    pairs: wp.array[wp.vec2i],
    pairids: wp.array[wp.vec2i],
    worlds: wp.array[int],
):
    item = wp.tid()
    length = prefix.shape[0]
    while item < prefix[length - 1]:
        lo = int(0)
        hi = length
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if prefix[mid] > item:
                hi = mid
            else:
                lo = mid + 1
        w = lo // n
        offset = item
        if lo > 0:
            offset -= prefix[lo - 1]
        a = order[lo]
        b = order[lo + 1 + offset]
        item += stride
        u, v = wp.min(a, b), wp.max(a, b)
        pair_id = ids[(u * (2 * n - u - 3)) // 2 + v - 1]
        if pair_id[0] < -1 and pair_id[1] < 0:
            continue
        if mesh.shape[0] > 1:
            mw = w % mesh.shape[0]
            if (kind[a] == GeomType.MESH and mesh[mw, a] < 0) or (
                kind[b] == GeomType.MESH and mesh[mw, b] < 0
            ):
                continue
        if pair_id[1] < 0:
            ma = float(0.0)
            mb = float(0.0)
            if pair_id[0] >= 0:
                p = pair_id[0]
                ma = (
                    pair_margin[w % pair_margin.shape[0], p]
                    + pair_gap[w % pair_gap.shape[0], p]
                )
            else:
                mw, gw = w % margins.shape[0], w % gaps.shape[0]
                ma = margins[mw, a] + gaps[gw, a]
                mb = margins[mw, b] + gaps[gw, b]
            if not _overlap(flags, a, b, w, bounds, radii, ma, mb, xpos, xmat):
                continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < capacity:
            if kind[a] > kind[b]:
                pairs[slot] = wp.vec2i(b, a)
            else:
                pairs[slot] = wp.vec2i(a, b)
            pairids[slot] = pair_id
            worlds[slot] = w


def sap_broadphase(m, d, ctx):
    """Append SAP candidates, preserving 3.17's full attempted count."""
    n, worlds = m.ngeom, d.nworld
    if n < 2 or not worlds:
        return
    size = worlds * n
    device = d.geom_xpos.device
    # Sort pairs in place. The segmented radix sort needs size elements of scratch.
    keys = wp.empty(2 * size, dtype=float, device=device)
    order = wp.empty(2 * size, dtype=int, device=device)
    upper = wp.empty((worlds, n), dtype=float, device=device)
    segments = wp.empty(worlds + 1, dtype=int, device=device)
    ranges = wp.empty(size, dtype=int, device=device)
    prefix = wp.empty_like(ranges)
    nw = worlds if max(m.pair_margin.shape[0], m.pair_gap.shape[0]) > 1 else 1
    inflation = wp.zeros((nw, n), dtype=float, device=device)
    if m.npair:
        wp.launch(
            _pair_bounds,
            (nw, m.npair),
            inputs=[m.pair_geom1, m.pair_geom2, m.pair_margin, m.pair_gap],
            outputs=[inflation],
            device=device,
        )
    axis = wp.normalize(wp.vec3(0.5935, 0.7790, 0.1235))
    wp.launch(
        _intervals,
        (worlds, n),
        inputs=[
            n,
            worlds,
            axis,
            m.geom_type,
            m.geom_dataid,
            m.geom_rbound,
            m.geom_margin,
            m.geom_gap,
            inflation,
            d.geom_xpos,
        ],
        outputs=[keys, upper, order, segments],
        device=device,
    )
    if m.opt.broadphase == BroadphaseType.SAP_TILE:
        wp.launch_tiled(
            _tile_sort(n),
            dim=worlds,
            inputs=[
                keys[:size].reshape((worlds, n)),
                order[:size].reshape((worlds, n)),
            ],
            device=device,
            block_dim=m.block_dim.segmented_sort,
        )
    else:
        wp.utils.segmented_sort_pairs(keys, order, size, segments)
    wp.launch(
        _ranges,
        (worlds, n),
        inputs=[n, keys, upper, order],
        outputs=[ranges],
        device=device,
    )
    wp.utils.array_scan(ranges, prefix, True)
    stride = 5 * size
    wp.launch(
        _sweep,
        stride,
        inputs=[
            n,
            stride,
            int(m.opt.broadphase_filter),
            order,
            prefix,
            m.nxn_pairid,
            m.geom_type,
            m.geom_dataid,
            m.geom_aabb,
            m.geom_rbound,
            m.geom_margin,
            m.geom_gap,
            m.pair_margin,
            m.pair_gap,
            d.geom_xpos,
            d.geom_xmat,
            d.naconmax,
        ],
        outputs=[
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
        ],
        device=device,
    )
