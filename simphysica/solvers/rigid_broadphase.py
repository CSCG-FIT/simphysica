# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Runtime filtering of the rigid solver compiled NXN geometry pair list.

The model compiler owns eligibility (body/weld filters, exclusions, explicit
pairs and collision sensors). Do not generate combinations here: the local
pass only evaluates the current bounds for pairs already in that list. The
sweep-and-prune variants in rigid_sap.py share the same bounds filter.
"""

import warp as wp

from .rigid_types import MAXVAL, BroadphaseFilter, GeomType

# Every native filter rule: half-space, bounding sphere, world AABB and OBB.
FILTERS = (
    BroadphaseFilter.PLANE
    | BroadphaseFilter.SPHERE
    | BroadphaseFilter.AABB
    | BroadphaseFilter.OBB
)


@wp.func
def _column(r: wp.mat33, i: int):
    return wp.vec3(r[0, i], r[1, i], r[2, i])


@wp.func
def _extent(size: wp.vec3, rotation: wp.mat33, axis: wp.vec3):
    return (
        wp.abs(size[0] * wp.dot(_column(rotation, 0), axis))
        + wp.abs(size[1] * wp.dot(_column(rotation, 1), axis))
        + wp.abs(size[2] * wp.dot(_column(rotation, 2), axis))
    )


@wp.func
def _world_box(size: wp.vec3, rotation: wp.mat33):
    # Enumerate the eight rotated corners like the pinned filter, rather than
    # summing absolute rotated half extents; the rounding then matches.
    hi = wp.vec3(-MAXVAL)
    lo = wp.vec3(MAXVAL)
    sign = wp.vec2(-1.0, 1.0)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                corner = rotation @ wp.vec3(
                    sign[i] * size[0], sign[j] * size[1], sign[k] * size[2]
                )
                hi = wp.max(hi, corner)
                lo = wp.min(lo, corner)
    return lo, hi


@wp.func
def _overlap(
    flags: int,
    a: int,
    b: int,
    w: int,
    bounds: wp.array3d[wp.vec3],
    radii: wp.array2d[float],
    ma: float,
    mb: float,
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
):
    rw = w % radii.shape[0]
    ra, rb = radii[rw, a], radii[rw, b]
    pa, pb = xpos[w, a], xpos[w, b]
    qa, qb = xmat[w, a], xmat[w, b]
    # A zero compiled bound denotes a half-space in the pinned filter.
    if ra == 0.0 or rb == 0.0:
        if flags & int(BroadphaseFilter.PLANE):
            if ra == 0.0:
                return wp.dot(pb - pa, _column(qa, 2)) <= rb + ma + mb
            return wp.dot(pa - pb, _column(qb, 2)) <= ra + ma + mb
        return True
    if flags & int(BroadphaseFilter.SPHERE):
        reach = ra + rb + ma + mb
        if wp.dot(pb - pa, pb - pa) > reach * reach:
            return False
    bw = w % bounds.shape[0]
    ca = qa @ bounds[bw, a, 0] + pa
    cb = qb @ bounds[bw, b, 0] + pb
    sa, sb = bounds[bw, a, 1], bounds[bw, b, 1]
    if flags & int(BroadphaseFilter.AABB):
        # World-axis boxes of the rotated local bounds, separated by margin.
        lo_a, hi_a = _world_box(sa, qa)
        lo_b, hi_b = _world_box(sb, qb)
        for i in range(3):
            if ca[i] + hi_a[i] + (ma + mb) < cb[i] + lo_b[i]:
                return False
            if cb[i] + hi_b[i] + (ma + mb) < ca[i] + lo_a[i]:
                return False
    if flags & int(BroadphaseFilter.OBB):
        # Six face normals, not the full 15-axis narrowphase SAT. Use the
        # same endpoint projections (rather than subtracting centers first).
        for i in range(6):
            axis = _column(qa, i % 3)
            if i >= 3:
                axis = _column(qb, i % 3)
            distance = wp.abs(wp.dot(cb, axis) - wp.dot(ca, axis))
            if _extent(sa, qa, axis) + _extent(sb, qb, axis) + (ma + mb) < distance:
                return False
    return True


@wp.kernel(enable_backward=False, grid_stride=True)
def _filter_pairs(
    flags: int,
    pairs: wp.array[wp.vec2i],
    ids: wp.array[wp.vec2i],
    kinds: wp.array[int],
    mesh: wp.array2d[int],
    bounds: wp.array3d[wp.vec3],
    radii: wp.array2d[float],
    margin: wp.array2d[float],
    gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    capacity: int,
    count: wp.array[int],
    out: wp.array[wp.vec2i],
    out_ids: wp.array[wp.vec2i],
    worlds: wp.array[int],
):
    w, i = wp.tid()
    pair = pairs[i]
    a, b = pair[0], pair[1]
    if mesh.shape[0] > 1:
        mw = w % mesh.shape[0]
        if (kinds[a] == GeomType.MESH and mesh[mw, a] < 0) or (
            kinds[b] == GeomType.MESH and mesh[mw, b] < 0
        ):
            return
    pair_ids = ids[i]
    explicit = pair_ids[0]
    if pair_ids[1] < 0:  # A collision sensor also requests non-overlapping candidates.
        ma, mb = float(0.0), float(0.0)
        if explicit >= 0:
            ma = (
                pair_margin[w % pair_margin.shape[0], explicit]
                + pair_gap[w % pair_gap.shape[0], explicit]
            )
        else:
            mw, gw = w % margin.shape[0], w % gap.shape[0]
            ma = margin[mw, a] + gap[gw, a]
            mb = margin[mw, b] + gap[gw, b]
        if not _overlap(flags, a, b, w, bounds, radii, ma, mb, xpos, xmat):
            return
    slot = wp.atomic_add(count, 0, 1)
    if slot < capacity:
        if kinds[a] > kinds[b]:
            pair = wp.vec2i(b, a)
        out[slot] = pair
        out_ids[slot] = pair_ids
        worlds[slot] = w


def nxn_broadphase(m, d, ctx):
    """Append candidate records and count attempts even beyond output capacity."""
    n = m.nxn_geom_pair_filtered.size
    if n:
        wp.launch(
            _filter_pairs,
            (d.nworld, n),
            inputs=[
                int(m.opt.broadphase_filter),
                m.nxn_geom_pair_filtered,
                m.nxn_pairid_filtered,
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
            device=d.geom_xpos.device,
            block_dim=m.block_dim.nxn_broadphase,
        )
