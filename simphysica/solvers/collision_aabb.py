# ruff: noqa: UP018
# Warp uses explicit casts to declare mutable kernel locals.
# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the local world-space shape AABBs for the rigid CollisionPipeline.

Local Warp implementation of world-space shape AABBs.
bounds it uses (``collision_core.compute_tight_aabb_from_support``), launched
by ``collision_pipeline``. The fused kernel also prepares narrow-phase shape
data and resets the contact counters, generation and broadphase pair count,
exactly as upstream does. Every shape is written, including shapes without
``COLLIDE_SHAPES``: the broadphase filters those, and particle pruning reads
their bounds.
"""

import warp as wp
from newton import GeoType

# newton._src.geometry.support_function.BOX_SUPPORT_DEADBAND
_BOX_DEADBAND = 1.0e-10
_EPS = 1.0e-12


@wp.func
def _unit_or_x(d: wp.vec3):
    if wp.length_sq(d) > _EPS:
        return wp.normalize(d)
    return wp.vec3(1.0, 0.0, 0.0)


@wp.func
def _support(kind: int, scale: wp.vec3, d: wp.vec3):
    """Local support point of a primitive along ``d`` (Newton conventions)."""
    if kind == GeoType.BOX:
        threshold = _BOX_DEADBAND * wp.length(d)
        sx = 1.0 if d[0] >= -threshold else -1.0
        sy = 1.0 if d[1] >= -threshold else -1.0
        sz = 1.0 if d[2] >= -threshold else -1.0
        return wp.vec3(sx * scale[0], sy * scale[1], sz * scale[2])
    if kind == GeoType.SPHERE:
        return _unit_or_x(d) * scale[0]
    if kind == GeoType.CAPSULE:
        # Radius in x, half-height in y, segment along local z.
        p = _unit_or_x(d) * scale[0]
        if d[2] >= 0.0:
            return p + wp.vec3(0.0, 0.0, scale[1])
        return p + wp.vec3(0.0, 0.0, -scale[1])
    if kind == GeoType.ELLIPSOID:
        a, b, c = scale[0], scale[1], scale[2]
        if wp.length_sq(d) > _EPS:
            adx, bdy, cdz = a * d[0], b * d[1], c * d[2]
            denom_sq = adx * adx + bdy * bdy + cdz * cdz
            if denom_sq > _EPS:
                denom = wp.sqrt(denom_sq)
                return wp.vec3(
                    (a * a) * d[0] / denom,
                    (b * b) * d[1] / denom,
                    (c * c) * d[2] / denom,
                )
        return wp.vec3(a, 0.0, 0.0)
    if kind == GeoType.CYLINDER:
        lateral = wp.vec3(scale[0], 0.0, 0.0)
        xy = wp.vec3(d[0], d[1], 0.0)
        if wp.length_sq(xy) > _EPS:
            n = wp.normalize(xy)
            lateral = wp.vec3(n[0] * scale[0], n[1] * scale[0], 0.0)
        if d[2] > 0.0:
            return wp.vec3(lateral[0], lateral[1], scale[1])
        if d[2] < 0.0:
            return wp.vec3(lateral[0], lateral[1], -scale[1])
        return lateral
    if kind == GeoType.CONE:
        # Apex at +z, base disk at -half_height.
        radius, half = scale[0], scale[1]
        apex = wp.vec3(0.0, 0.0, half)
        xy = wp.vec3(d[0], d[1], 0.0)
        xy_len = wp.length(xy)
        k = float(0.0)
        if half > _EPS:
            k = radius / (2.0 * half)
        if xy_len <= _EPS:
            if d[2] >= 0.0:
                return apex
            return wp.vec3(radius, 0.0, -half)
        if d[2] >= k * xy_len:
            return apex
        n = xy / xy_len
        return wp.vec3(n[0] * radius, n[1] * radius, -half)
    if kind == GeoType.PLANE:
        # Finite plane: half extents in x/y, lying in local z = 0.
        sx = 1.0 if d[0] >= 0.0 else -1.0
        sy = 1.0 if d[1] >= 0.0 else -1.0
        return wp.vec3(sx * scale[0], sy * scale[1], 0.0)
    # Unhandled types (NONE, GAUSSIAN) collapse to the origin, as upstream.
    return wp.vec3(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def compute_shape_aabbs(
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_collision_radius: wp.array[float],
    shape_source_ptr: wp.array[wp.uint64],
    shape_margin: wp.array[float],
    shape_gap: wp.array[float],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    contact_counters: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    broad_phase_pair_count: wp.array[wp.int32],
    num_contact_counters: int,
    aabb_lower: wp.array[wp.vec3],
    aabb_upper: wp.array[wp.vec3],
    geom_data: wp.array[wp.vec4],
    geom_xform: wp.array[wp.transform],
):
    """Same arguments and outputs as Newton's fused AABB/counter kernel."""
    shape = wp.tid()
    if shape == 0:
        for c in range(num_contact_counters):
            contact_counters[c] = 0
        g = contact_generation[0]
        if g == 2147483647:
            g = 0
        else:
            g = g + 1
        contact_generation[0] = g
        broad_phase_pair_count[0] = 0

    body = shape_body[shape]
    kind = shape_type[shape]
    X_ws = shape_transform[shape]
    if body != -1:
        X_ws = wp.transform_multiply(body_q[body], shape_transform[shape])
    pos = wp.transform_get_translation(X_ws)
    q = wp.transform_get_rotation(X_ws)
    margin = shape_margin[shape]
    grow = margin + shape_gap[shape]
    expand = wp.vec3(grow, grow, grow)
    scale = shape_scale[shape]
    geom_scale = scale

    if kind == GeoType.PLANE and scale[0] == 0.0 and scale[1] == 0.0:
        # Infinite plane: bounding-sphere box.
        r = shape_collision_radius[shape]
        half = wp.vec3(r, r, r)
        aabb_lower[shape] = pos - half - expand
        aabb_upper[shape] = pos + half + expand
    elif kind == GeoType.MESH or kind == GeoType.HFIELD or kind == GeoType.CONVEX_MESH:
        # Builder-baked (scaled) local AABB, rotated into the world frame.
        lo = shape_collision_aabb_lower[shape]
        hi = shape_collision_aabb_upper[shape]
        center = wp.quat_rotate(q, (lo + hi) * 0.5) + pos
        half = (hi - lo) * 0.5
        r0 = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
        r1 = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
        r2 = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
        world_half = wp.vec3(
            wp.abs(r0[0]) * half[0] + wp.abs(r1[0]) * half[1] + wp.abs(r2[0]) * half[2],
            wp.abs(r0[1]) * half[0] + wp.abs(r1[1]) * half[1] + wp.abs(r2[1]) * half[2],
            wp.abs(r0[2]) * half[0] + wp.abs(r1[2]) * half[1] + wp.abs(r2[2]) * half[2],
        )
        aabb_lower[shape] = center - world_half - expand
        aabb_upper[shape] = center + world_half + expand
    else:
        if kind == GeoType.PLANE:
            geom_scale = wp.vec3(scale[0] * 0.5, scale[1] * 0.5, 0.0)
        # World axes in the shape frame: rows of R, i.e. columns of R^T.
        rt = wp.transpose(wp.quat_to_matrix(q))
        ax = wp.vec3(rt[0, 0], rt[1, 0], rt[2, 0])
        ay = wp.vec3(rt[0, 1], rt[1, 1], rt[2, 1])
        az = wp.vec3(rt[0, 2], rt[1, 2], rt[2, 2])
        upper = wp.vec3(
            wp.dot(ax, _support(kind, geom_scale, ax)),
            wp.dot(ay, _support(kind, geom_scale, ay)),
            wp.dot(az, _support(kind, geom_scale, az)),
        )
        lower = wp.vec3(
            wp.dot(ax, _support(kind, geom_scale, -ax)),
            wp.dot(ay, _support(kind, geom_scale, -ay)),
            wp.dot(az, _support(kind, geom_scale, -az)),
        )
        aabb_lower[shape] = lower + pos - expand
        aabb_upper[shape] = upper + pos + expand

    geom_data[shape] = wp.vec4(geom_scale[0], geom_scale[1], geom_scale[2], margin)
    geom_xform[shape] = X_ws
