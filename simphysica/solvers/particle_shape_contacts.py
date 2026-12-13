# ruff: noqa: UP018, RUF046
# Warp uses explicit casts to declare mutable kernel locals.
# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the local particle/shape soft contacts for boxes, cylinders and meshes.

Ported from Newton's ``geometry/kernels.py:create_soft_contacts`` and its SDF
helpers. Candidates are every world-compatible (particle, shape) pair, in
Newton's order; ``ParticleFlags.ACTIVE`` and ``ShapeFlags.COLLIDE_PARTICLES``
stay per-thread so later flag edits need no rebuild. A contact is emitted when
the signed distance is below ``margin + shape_margin + radius``. The counter
counts every contact, while rows past ``soft_contact_max`` are dropped, as in
Newton. ``body_pos``/``body_vel`` are in the body frame and the normal in world
axes. Only the shape types production uses are ported; see
``unsupported_reason``. ``collision_pipeline`` launches the kernels.

``prune_soft_pairs`` and ``create_soft_contacts_pruned`` add conservative
per-pair AABB rejection: a bounded GPU queue and a persistent launch remove
rejected pairs; overflow visits every original candidate with the same
conservative guard. The rigid stage of ``collision_pipeline`` refreshes every
shape's world AABB before these kernels run, so pruning needs no host count,
allocation or stale pair reuse; unit mesh scales keep the source-space mesh
query inside the AABB bound.
"""

import numpy as np
import warp as wp
from newton import GeoType, ParticleFlags, ShapeFlags

LOCAL_TYPES = (GeoType.BOX, GeoType.CYLINDER, GeoType.MESH, GeoType.CONVEX_MESH)
_MESH_TYPES = (int(GeoType.MESH), int(GeoType.CONVEX_MESH))


@wp.func
def sdf_box(point: wp.vec3, hx: float, hy: float, hz: float):
    qx = abs(point[0]) - hx
    qy = abs(point[1]) - hy
    qz = abs(point[2]) - hz
    e = wp.vec3(wp.max(qx, 0.0), wp.max(qy, 0.0), wp.max(qz, 0.0))
    return wp.length(e) + wp.min(wp.max(qx, wp.max(qy, qz)), 0.0)


@wp.func
def sdf_box_grad(point: wp.vec3, hx: float, hy: float, hz: float):
    qx = abs(point[0]) - hx
    qy = abs(point[1]) - hy
    qz = abs(point[2]) - hz
    if qx > 0.0 or qy > 0.0 or qz > 0.0:
        x = wp.clamp(point[0], -hx, hx)
        y = wp.clamp(point[1], -hy, hy)
        z = wp.clamp(point[2], -hz, hz)
        return wp.normalize(point - wp.vec3(x, y, z))
    sx = wp.sign(point[0])
    sy = wp.sign(point[1])
    sz = wp.sign(point[2])
    # Inside: the least-penetrated face; Newton's tie rules are kept verbatim.
    if (qx > qy and qx > qz) or (qy == 0.0 and qz == 0.0):
        return wp.vec3(sx, 0.0, 0.0)
    if (qy > qx and qy > qz) or (qx == 0.0 and qz == 0.0):
        return wp.vec3(0.0, sy, 0.0)
    return wp.vec3(0.0, 0.0, sz)


@wp.func
def sdf_cylinder(point: wp.vec3, radius: float, half_height: float):
    """Z-axis cylinder (Newton's equal-radius branch)."""
    dx = wp.length(wp.vec3(point[0], point[1], 0.0)) - radius
    dy = wp.abs(point[2]) - half_height
    return wp.min(wp.max(dx, dy), 0.0) + wp.length(
        wp.vec2(wp.max(dx, 0.0), wp.max(dy, 0.0))
    )


@wp.func
def sdf_cylinder_grad(point: wp.vec3, radius: float, half_height: float):
    eps = 1.0e-8
    v = wp.vec3(point[0], point[1], 0.0)
    v_len = wp.length(v)
    radial = wp.vec3(0.0, 0.0, 1.0)
    if v_len > eps:
        radial = v / v_len
    axial = wp.vec3(0.0, 0.0, wp.sign(point[2]))
    dx = v_len - radius
    dy = wp.abs(point[2]) - half_height
    grad = wp.vec3()
    if dx > 0.0 and dy > 0.0:
        g = radial * dx + axial * dy
        g_len = wp.length(g)
        if g_len > eps:
            grad = g / g_len
        else:
            grad = radial
    elif dx > dy:
        grad = radial
    else:
        grad = axial
    return grad


@wp.func
def soft_contact(
    tid: int,
    particle_index: int,
    shape_index: int,
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[int],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.uint64],
    shape_world: wp.array[int],
    margin: float,
    shape_margin: wp.array[float],
    soft_contact_max: int,
    shape_flags: wp.array[wp.int32],
    soft_contact_count: wp.array[int],
    soft_contact_particle: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_tids: wp.array[int],
):
    """Test one candidate pair and append its contact row."""
    if (particle_flags[particle_index] & ParticleFlags.ACTIVE) == 0:
        return
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    particle_world_id = particle_world[particle_index]
    shape_world_id = shape_world[shape_index]
    if (
        particle_world_id != -1
        and shape_world_id != -1
        and particle_world_id != shape_world_id
    ):
        return

    rigid_index = shape_body[shape_index]
    px = particle_q[particle_index]
    radius = particle_radius[particle_index]
    X_wb = wp.transform_identity()
    if rigid_index >= 0:
        X_wb = body_q[rigid_index]
    X_bs = shape_transform[shape_index]
    X_ws = wp.transform_multiply(X_wb, X_bs)
    X_sw = wp.transform_inverse(X_ws)
    x_local = wp.transform_point(X_sw, px)

    geo_type = shape_type[shape_index]
    geo_scale = shape_scale[shape_index]
    s_margin = float(0.0)
    if shape_margin.shape[0] > 0:
        s_margin = shape_margin[shape_index]

    d = float(1.0e6)
    n = wp.vec3()
    v = wp.vec3()
    if geo_type == GeoType.BOX:
        d = sdf_box(x_local, geo_scale[0], geo_scale[1], geo_scale[2])
        n = sdf_box_grad(x_local, geo_scale[0], geo_scale[1], geo_scale[2])
    if geo_type == GeoType.CYLINDER:
        d = sdf_cylinder(x_local, geo_scale[0], geo_scale[1])
        n = sdf_cylinder_grad(x_local, geo_scale[0], geo_scale[1])
    if geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH:
        mesh = shape_source_ptr[shape_index]
        min_scale = wp.min(
            wp.min(wp.abs(geo_scale[0]), wp.abs(geo_scale[1])), wp.abs(geo_scale[2])
        )
        # Newton's query radius: the global margin is not rescaled.
        query = wp.mesh_query_point_sign_parity(
            mesh,
            wp.cw_div(x_local, geo_scale),
            margin + s_margin / min_scale + radius / min_scale,
        )
        if query.result:
            shape_p = wp.cw_mul(
                wp.mesh_eval_position(mesh, query.face, query.u, query.v), geo_scale
            )
            shape_v = wp.cw_mul(
                wp.mesh_eval_velocity(mesh, query.face, query.u, query.v), geo_scale
            )
            delta = x_local - shape_p
            d = wp.length(delta) * query.sign
            n = wp.normalize(delta) * query.sign
            v = shape_v

    if d < margin + s_margin + radius:
        index = wp.atomic_add(soft_contact_count, 0, 1)
        if tid < soft_contact_tids.shape[0]:
            soft_contact_tids[tid] = index
        if index < soft_contact_max:
            # Raw closest surface point; the shape margin is applied by the solver.
            soft_contact_shape[index] = shape_index
            soft_contact_body_pos[index] = wp.transform_point(X_bs, x_local - n * d)
            soft_contact_body_vel[index] = wp.transform_vector(X_bs, v)
            soft_contact_particle[index] = particle_index
            soft_contact_indices[index] = wp.vec3i(particle_index, -1, -1)
            soft_contact_barycentric[index] = wp.vec3(1.0, 0.0, 0.0)
            soft_contact_normal[index] = wp.transform_vector(X_ws, n)


@wp.kernel(enable_backward=False)
def create_soft_contacts(
    pairs: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[int],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.uint64],
    shape_world: wp.array[int],
    margin: float,
    shape_margin: wp.array[float],
    soft_contact_max: int,
    shape_flags: wp.array[wp.int32],
    soft_contact_count: wp.array[int],
    soft_contact_particle: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_tids: wp.array[int],
):
    tid = wp.tid()
    pair = pairs[tid]
    soft_contact(
        tid,
        pair[0],
        pair[1],
        particle_q,
        particle_radius,
        particle_flags,
        particle_world,
        body_q,
        shape_transform,
        shape_body,
        shape_type,
        shape_scale,
        shape_source_ptr,
        shape_world,
        margin,
        shape_margin,
        soft_contact_max,
        shape_flags,
        soft_contact_count,
        soft_contact_particle,
        soft_contact_indices,
        soft_contact_barycentric,
        soft_contact_shape,
        soft_contact_body_pos,
        soft_contact_body_vel,
        soft_contact_normal,
        soft_contact_tids,
    )


@wp.kernel
def prune_soft_pairs(
    pairs: wp.array[wp.vec2i],
    positions: wp.array[wp.vec3],
    radii: wp.array[float],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gaps: wp.array[float],
    margin: float,
    ids: wp.array[int],
    count: wp.array[int],
):
    tid = wp.tid()
    pair = pairs[tid]
    particle, shape = pair[0], pair[1]
    x = positions[particle]
    expansion = wp.vec3(radii[particle] + margin + wp.max(0.0, -gaps[shape]))
    lo, hi = lower[shape] - expansion, upper[shape] + expansion
    if (
        x[0] >= lo[0]
        and x[0] <= hi[0]
        and x[1] >= lo[1]
        and x[1] <= hi[1]
        and x[2] >= lo[2]
        and x[2] <= hi[2]
    ):
        index = wp.atomic_add(count, 0, 1)
        if index < ids.shape[0]:
            ids[index] = tid


@wp.kernel(enable_backward=False)
def create_soft_contacts_pruned(
    candidate_ids: wp.array[int],
    candidate_count: wp.array[int],
    launch_threads: int,
    soft_rigid_contact_pairs: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[int],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.uint64],
    shape_world: wp.array[int],
    margin: float,
    shape_margin: wp.array[float],
    soft_contact_max: int,
    shape_flags: wp.array[wp.int32],
    shape_gap: wp.array[float],
    aabb_lower: wp.array[wp.vec3],
    aabb_upper: wp.array[wp.vec3],
    # outputs
    soft_contact_count: wp.array[int],
    soft_contact_particle: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_tids: wp.array[int],
):
    thread = wp.tid()
    compact = candidate_count[0] <= candidate_ids.shape[0]
    count = soft_rigid_contact_pairs.shape[0]
    if compact:
        count = candidate_count[0]
    for work in range(thread, count, launch_threads):
        tid = work
        if compact:
            tid = candidate_ids[work]
        pair = soft_rigid_contact_pairs[tid]
        particle_index = pair[0]
        shape_index = pair[1]
        # The refreshed world AABBs already contain rigid margin and gap. Expand
        # by the full particle query distance (all local types are bounded).
        expansion = wp.vec3(
            margin
            + particle_radius[particle_index]
            + wp.max(0.0, -shape_gap[shape_index])
        )
        lo = aabb_lower[shape_index] - expansion
        hi = aabb_upper[shape_index] + expansion
        position = particle_q[particle_index]
        if (
            position[0] < lo[0]
            or position[0] > hi[0]
            or position[1] < lo[1]
            or position[1] > hi[1]
            or position[2] < lo[2]
            or position[2] > hi[2]
        ):
            continue
        soft_contact(
            tid,
            particle_index,
            shape_index,
            particle_q,
            particle_radius,
            particle_flags,
            particle_world,
            body_q,
            shape_transform,
            shape_body,
            shape_type,
            shape_scale,
            shape_source_ptr,
            shape_world,
            margin,
            shape_margin,
            soft_contact_max,
            shape_flags,
            soft_contact_count,
            soft_contact_particle,
            soft_contact_indices,
            soft_contact_barycentric,
            soft_contact_shape,
            soft_contact_body_pos,
            soft_contact_body_vel,
            soft_contact_normal,
            soft_contact_tids,
        )


def candidate_pairs(model) -> np.ndarray:
    """World-compatible (particle, shape) pairs in the local order.

    Global particles pair with every shape, local particles with every global
    shape, then with their own world's shapes (stable world order). Reads
    host data, so call at build time; callers may later keep subsets.
    """
    pw = np.asarray(model.particle_world.numpy(), dtype=np.int64)
    sw = np.asarray(model.shape_world.numpy(), dtype=np.int64)
    worlds = int(model.world_count)
    shapes = np.arange(len(sw))
    cols = []
    glob = np.flatnonzero(pw < 0)
    if len(glob) and len(shapes):
        cols.append((np.repeat(glob, len(shapes)), np.tile(shapes, len(glob))))
    local = np.flatnonzero((pw >= 0) & (pw < worlds))
    global_shapes = shapes[sw < 0]
    if len(local) and len(global_shapes):
        cols.append(
            (np.repeat(local, len(global_shapes)), np.tile(global_shapes, len(local)))
        )
    in_world = (sw >= 0) & (sw < worlds)
    order = np.argsort(sw[in_world], kind="stable")
    sorted_world, by_world = sw[in_world][order], shapes[in_world][order]
    start = np.searchsorted(sorted_world, pw[local])
    reps = np.searchsorted(sorted_world, pw[local], side="right") - start
    if reps.sum():
        within = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        cols.append((np.repeat(local, reps), by_world[np.repeat(start, reps) + within]))
    pairs = np.empty((0, 2), np.int64)
    if cols:
        pairs = np.column_stack(
            (np.concatenate([c[0] for c in cols]), np.concatenate([c[1] for c in cols]))
        )
    return pairs.astype(np.int32).reshape(-1, 2)


def unsupported_reason(model, pairs: np.ndarray) -> str | None:
    """Why the local kernel cannot serve these candidates, or None.

    Supported: boxes, cylinders and unit-scale (convex) meshes. Spheres,
    capsules, cones, ellipsoids, planes, heightfields and scaled meshes are
    not ported.
    """
    shapes = np.flatnonzero(np.bincount(pairs[:, 1], minlength=model.shape_count))
    kinds = model.shape_type.numpy()[shapes]
    local = np.isin(kinds, [int(t) for t in LOCAL_TYPES])
    if not local.all():
        names = sorted({GeoType(int(k)).name for k in kinds[~local]})
        return f"particle/shape contacts with shape types {names}"
    mesh = np.isin(kinds, _MESH_TYPES)
    if np.any(model.shape_scale.numpy()[shapes][mesh] != 1.0):
        return "particle/shape contacts with non-unit mesh scale"
    return None
