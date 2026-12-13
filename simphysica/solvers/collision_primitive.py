# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Local Warp implementation of the collision kernel.

###########################################################################
# ATTENTION
#
# This file is used by the rigid solver. Be careful when making changes. Verify that
# everything in the rigid solver still works after your changes. Try to avoid too
# many dependencies on other files.
#
###########################################################################


"""Collision detection functions for primitive geometric shapes.

Conventions:
    - Normal: points from first geometry into second geometry (unit length)
    - Position: midpoint between the two contacting surfaces
    - Distance: negative = penetration, positive = separation, zero = touching
    - Geometry order: collide_A_B() means A is geom 0, B is geom 1

Returns (single contact): (distance: float, position: vec3, normal: vec3)
Returns (multi contact): (distances: vecN, positions: matNx3, normals: vecN or matNx3)
                        Use MAXVAL for unpopulated contact slots.
"""

import math

import warp as wp

MAXVAL = 1e10  # newton.core.types.MAXVAL (mjMAXVAL)


@wp.func
def safe_div(x: float, y: float) -> float:
    """``x / y`` with ``y == 0`` replaced by newton.math.EPSILON (1e-15)."""
    return x / wp.where(y != 0.0, y, 1.0e-15)


@wp.func
def normalize_with_norm(x: wp.vec3):
    """Unit vector and length; a zero vector is returned unchanged."""
    norm = wp.length(x)
    if norm == 0.0:
        return x, 0.0
    return x / norm, norm


# Local type definitions for use within kernels
_mat23f = wp.types.matrix((2, 3), wp.float32)
_mat43f = wp.types.matrix((4, 3), wp.float32)

MINVAL = 1e-15

# For near-upright cylinders on planes, switch to fixed tripod mode when the
# axis-vs-plane-normal angle is below this threshold [deg].
CYLINDER_FLAT_MODE_DEG = 22.5
CYLINDER_FLAT_MODE_COS = float(math.cos(math.radians(CYLINDER_FLAT_MODE_DEG)))


@wp.func
def closest_segment_point(a: wp.vec3, b: wp.vec3, pt: wp.vec3) -> wp.vec3:
    """Returns the closest point on the a-b line segment to a point pt."""
    ab = b - a
    t = wp.dot(pt - a, ab) / (wp.dot(ab, ab) + 1e-6)
    return a + wp.clamp(t, 0.0, 1.0) * ab


@wp.func
def collide_plane_sphere(
    plane_normal: wp.vec3, plane_pos: wp.vec3, sphere_pos: wp.vec3, sphere_radius: float
) -> tuple[float, wp.vec3]:
    """Return the signed distance and contact midpoint of a sphere against a plane."""
    dist = wp.dot(sphere_pos - plane_pos, plane_normal) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + 0.5 * dist)
    return dist, pos


@wp.func
def collide_sphere_sphere(
    # In:
    pos1: wp.vec3,
    radius1: float,
    pos2: wp.vec3,
    radius2: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Sphere-sphere collision calculation.

    Args:
      pos1: Center position of the first sphere
      radius1: Radius of the first sphere
      pos2: Center position of the second sphere
      radius2: Radius of the second sphere

    Returns:
      Tuple containing:
        dist: Distance between sphere surfaces (negative if overlapping)
        pos: Contact position
        n: Contact normal vector
    """
    dir = pos2 - pos1
    dist = wp.length(dir)
    if dist == 0.0:
        n = wp.vec3(1.0, 0.0, 0.0)
    else:
        n = dir / dist
    dist = dist - (radius1 + radius2)
    pos = pos1 + n * (radius1 + 0.5 * dist)
    return dist, pos, n


@wp.func
def collide_sphere_capsule(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-capsule collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      capsule_pos: Center position of the capsule
      capsule_axis: Axis direction of the capsule
      capsule_radius: Radius of the capsule
      capsule_half_length: Half length of the capsule

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward capsule)
    """

    # Calculate capsule segment
    segment = capsule_axis * capsule_half_length

    # Find closest point on capsule centerline to sphere center
    pt = closest_segment_point(capsule_pos - segment, capsule_pos + segment, sphere_pos)

    # Use sphere-sphere collision between sphere and closest point
    return collide_sphere_sphere(sphere_pos, sphere_radius, pt, capsule_radius)


@wp.func
def collide_capsule_capsule(
    # In:
    cap1_pos: wp.vec3,
    cap1_axis: wp.vec3,
    cap1_radius: float,
    cap1_half_length: float,
    cap2_pos: wp.vec3,
    cap2_axis: wp.vec3,
    cap2_radius: float,
    cap2_half_length: float,
) -> tuple[wp.vec2, wp.types.matrix((2, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for capsule-capsule collision.

    Args:
      cap1_pos: Center position of the first capsule
      cap1_axis: Axis direction of the first capsule
      cap1_radius: Radius of the first capsule
      cap1_half_length: Half length of the first capsule
      cap2_pos: Center position of the second capsule
      cap2_axis: Axis direction of the second capsule
      cap2_radius: Radius of the second capsule
      cap2_half_length: Half length of the second capsule

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for invalid contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normal: Shared contact normal vector (from capsule 1 toward capsule 2)
    """
    contact_dist = wp.vec2(MAXVAL, MAXVAL)
    contact_pos = _mat23f()
    contact_normal = wp.vec3()

    # Calculate scaled axes and center difference
    axis1 = cap1_axis * cap1_half_length
    axis2 = cap2_axis * cap2_half_length
    dif = cap1_pos - cap2_pos

    # Compute matrix coefficients and determinant
    ma = wp.dot(axis1, axis1)
    mb = -wp.dot(axis1, axis2)
    mc = wp.dot(axis2, axis2)
    u = -wp.dot(axis1, dif)
    v = wp.dot(axis2, dif)
    det = ma * mc - mb * mb

    # Non-parallel axes: 1 contact
    if wp.abs(det) >= MINVAL:
        inv_det = 1.0 / det
        x1 = (mc * u - mb * v) * inv_det
        x2 = (ma * v - mb * u) * inv_det

        if x1 > 1.0:
            x1 = 1.0
            x2 = (v - mb) / mc
        elif x1 < -1.0:
            x1 = -1.0
            x2 = (v + mb) / mc

        if x2 > 1.0:
            x2 = 1.0
            x1 = wp.clamp((u - mb) / ma, -1.0, 1.0)
        elif x2 < -1.0:
            x2 = -1.0
            x1 = wp.clamp((u + mb) / ma, -1.0, 1.0)

        # Find nearest points
        vec1 = cap1_pos + axis1 * x1
        vec2 = cap2_pos + axis2 * x2

        dist, pos, normal = collide_sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        contact_dist[0] = dist
        contact_pos[0] = pos
        contact_normal = normal

    # Parallel axes: 2 contacts (use first contact's normal for both)
    else:
        # First contact: positive end of capsule 1
        vec1 = cap1_pos + axis1
        x2 = wp.clamp((v - mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = collide_sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        contact_dist[0] = dist
        contact_pos[0] = pos
        contact_normal = normal  # Use first contact's normal for both

        # Second contact: negative end of capsule 1
        vec1 = cap1_pos - axis1
        x2 = wp.clamp((v + mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, _normal = collide_sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        contact_dist[1] = dist
        contact_pos[1] = pos

    return contact_dist, contact_pos, contact_normal


@wp.func
def collide_plane_capsule(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[wp.vec2, wp.types.matrix((2, 3), wp.float32), wp.mat33]:
    """Core contact geometry calculation for plane-capsule collision.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      capsule_pos: Center position of the capsule
      capsule_axis: Axis direction of the capsule
      capsule_radius: Radius of the capsule
      capsule_half_length: Half length of the capsule

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances
        contact_pos: Matrix of contact positions (one per row)
        contact_frame: Contact frame for both contacts
    """

    n = plane_normal
    axis = capsule_axis

    # align contact frames with capsule axis
    b, b_norm = normalize_with_norm(axis - n * wp.dot(n, axis))

    if b_norm < 0.5:
        if -0.5 < n[1] and n[1] < 0.5:
            b = wp.vec3(0.0, 1.0, 0.0)
        else:
            b = wp.vec3(0.0, 0.0, 1.0)

    c = wp.cross(n, b)
    frame = wp.mat33(n[0], n[1], n[2], b[0], b[1], b[2], c[0], c[1], c[2])
    segment = axis * capsule_half_length

    # First contact (positive end of capsule)
    dist1, pos1 = collide_plane_sphere(
        n, plane_pos, capsule_pos + segment, capsule_radius
    )

    # Second contact (negative end of capsule)
    dist2, pos2 = collide_plane_sphere(
        n, plane_pos, capsule_pos - segment, capsule_radius
    )

    dist = wp.vec2(dist1, dist2)
    pos = _mat23f(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2])

    return dist, pos, frame


@wp.func
def collide_plane_ellipsoid(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    ellipsoid_pos: wp.vec3,
    ellipsoid_rot: wp.mat33,
    ellipsoid_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for plane-ellipsoid collision.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      ellipsoid_pos: Center position of the ellipsoid
      ellipsoid_rot: Rotation matrix of the ellipsoid
      ellipsoid_size: Size (radii) of the ellipsoid along each axis

    Returns:
      Tuple containing:
        dist: Distance from ellipsoid surface to plane (negative if penetrating)
        pos: Contact position on ellipsoid surface
        normal: Contact normal vector (plane normal direction)
    """
    sphere_support = -wp.normalize(
        wp.cw_mul(wp.transpose(ellipsoid_rot) @ plane_normal, ellipsoid_size)
    )
    pos = ellipsoid_pos + ellipsoid_rot @ wp.cw_mul(sphere_support, ellipsoid_size)
    dist = wp.dot(plane_normal, pos - plane_pos)
    pos = pos - plane_normal * dist * 0.5

    return dist, pos, plane_normal


@wp.func
def collide_plane_box(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
    margin: float = 0.0,
) -> tuple[wp.vec4, wp.types.matrix((4, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for plane-box collision.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      box_pos: Center position of the box
      box_rot: Rotation matrix of the box
      box_size: Half-extents of the box along each axis
      margin: Contact margin for early contact generation (default: 0.0)

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normal: contact normal vector
    """

    corner = wp.vec3()
    center_dist = wp.dot(box_pos - plane_pos, plane_normal)

    dist = wp.vec4(MAXVAL)
    pos = _mat43f()

    # Test all corners and keep up to 4 deepest (most negative) contacts.
    # Track the current worst kept contact by index for O(1) replacement checks.
    ncontact = wp.int32(0)
    worst_idx = wp.int32(0)
    for i in range(8):
        # get corner in local coordinates
        corner.x = wp.where((i & 1) != 0, box_size.x, -box_size.x)
        corner.y = wp.where((i & 2) != 0, box_size.y, -box_size.y)
        corner.z = wp.where((i & 4) != 0, box_size.z, -box_size.z)

        # get corner in global coordinates relative to box center
        corner = box_rot @ corner

        # Compute distance to plane and skip corners beyond margin.
        ldist = wp.dot(plane_normal, corner)
        cdist = center_dist + ldist
        if cdist > margin:
            continue

        cpos = corner + box_pos - 0.5 * plane_normal * cdist

        if ncontact < 4:
            dist[ncontact] = cdist
            pos[ncontact] = cpos
            if ncontact == 0 or cdist > dist[worst_idx]:
                worst_idx = ncontact
            ncontact += 1
        else:
            if cdist < dist[worst_idx]:
                dist[worst_idx] = cdist
                pos[worst_idx] = cpos

                # Recompute worst index (largest distance among kept contacts).
                worst_idx = 0
                if dist[1] > dist[worst_idx]:
                    worst_idx = 1
                if dist[2] > dist[worst_idx]:
                    worst_idx = 2
                if dist[3] > dist[worst_idx]:
                    worst_idx = 3

    return dist, pos, plane_normal


@wp.func
def collide_sphere_cylinder(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-cylinder collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      cylinder_pos: Center position of the cylinder
      cylinder_axis: Axis direction of the cylinder
      cylinder_radius: Radius of the cylinder
      cylinder_half_height: Half height of the cylinder

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward cylinder)
    """
    vec = sphere_pos - cylinder_pos
    x = wp.dot(vec, cylinder_axis)

    a_proj = cylinder_axis * x
    p_proj = vec - a_proj
    p_proj_sqr = wp.dot(p_proj, p_proj)

    collide_side = wp.abs(x) < cylinder_half_height
    collide_cap = p_proj_sqr < (cylinder_radius * cylinder_radius)

    if collide_side and collide_cap:
        dist_cap = cylinder_half_height - wp.abs(x)
        dist_radius = cylinder_radius - wp.sqrt(p_proj_sqr)

        if dist_cap < dist_radius:
            collide_side = False
        else:
            collide_cap = False

    # side collision
    if collide_side:
        pos_target = cylinder_pos + a_proj
        return collide_sphere_sphere(
            sphere_pos, sphere_radius, pos_target, cylinder_radius
        )
    # cap collision
    elif collide_cap:
        if x > 0.0:
            # top cap
            pos_cap = cylinder_pos + cylinder_axis * cylinder_half_height
            plane_normal = cylinder_axis
        else:
            # bottom cap
            pos_cap = cylinder_pos - cylinder_axis * cylinder_half_height
            plane_normal = -cylinder_axis

        dist, pos = collide_plane_sphere(
            plane_normal, pos_cap, sphere_pos, sphere_radius
        )
        return dist, pos, -plane_normal  # flip normal after position calculation
    # corner collision
    else:
        inv_len = safe_div(1.0, wp.sqrt(p_proj_sqr))
        p_proj = p_proj * (cylinder_radius * inv_len)

        cap_offset = cylinder_axis * (wp.sign(x) * cylinder_half_height)
        pos_corner = cylinder_pos + cap_offset + p_proj

        return collide_sphere_sphere(sphere_pos, sphere_radius, pos_corner, 0.0)


@wp.func
def collide_plane_cylinder(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[wp.vec4, wp.types.matrix((4, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for plane-cylinder collision.

    Uses two contact modes:

    - Flat-surface mode (near upright): fixed-orientation stable tripod on
      the near cap plus one deepest rim point.
    - Rolling mode: 1 deepest rim point + 2 side-generator contacts + 1
      near-cap rim contact (one generator typically merges with the deepest
      point, leaving 3 contacts).

    Args:
      plane_normal: Normal vector of the plane.
      plane_pos: Position point on the plane.
      cylinder_pos: Center position of the cylinder.
      cylinder_axis: Axis direction of the cylinder.
      cylinder_radius: Radius of the cylinder.
      cylinder_half_height: Half height of the cylinder.

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated).
        contact_pos: Matrix of contact positions (one per row).
        contact_normal: Contact normal (plane normal).
    """
    contact_dist = wp.vec4(MAXVAL)
    contact_pos = _mat43f()

    n = plane_normal
    axis = cylinder_axis

    # Orient axis toward the plane
    dot_na = wp.dot(n, axis)
    if dot_na > 0.0:
        axis = -axis
        dot_na = -dot_na

    # Near cap center (the cap closer to the plane)
    cap_center = cylinder_pos + axis * cylinder_half_height

    # Build cap-plane directions.
    # perp_align tracks the deepest radial direction wrt the plane.
    perp_align = -n + axis * dot_na
    perp_align_len_sq = wp.dot(perp_align, perp_align)
    has_align = perp_align_len_sq > 1e-10
    if has_align:
        perp_align = perp_align * (1.0 / wp.sqrt(perp_align_len_sq))

    # perp_fixed gives a deterministic world-anchored rim orientation.
    ref = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(wp.dot(axis, ref)) > 0.9:
        ref = wp.vec3(0.0, 1.0, 0.0)
    perp_fixed = ref - axis * wp.dot(axis, ref)
    perp_fixed = wp.normalize(perp_fixed)

    abs_dot = -dot_na  # in [0, 1], where 1 is upright
    flat_mode_cos = wp.static(CYLINDER_FLAT_MODE_COS)
    in_flat_surface_mode = abs_dot >= flat_mode_cos
    deepest_perp = wp.where(has_align, perp_align, perp_fixed)
    deepest_pt = cap_center + deepest_perp * cylinder_radius
    deepest_d = wp.dot(deepest_pt - plane_pos, n)
    deepest_pos = deepest_pt - n * (deepest_d * 0.5)

    # Emit deepest contact first, then add extra contacts only if they are
    # sufficiently far from deepest in world space.
    contact_dist[0] = deepest_d
    contact_pos[0] = deepest_pos
    ncontact = wp.int32(1)
    merge_threshold = 0.01 * wp.max(cylinder_radius, cylinder_half_height)
    merge_threshold_sq = merge_threshold * merge_threshold

    # Near-upright flat mode: fixed tripod + deepest point (no blending).
    # The tripod orientation is purely fixed/world-anchored and does not
    # depend on the deepest-point direction.
    if in_flat_surface_mode:
        u_fixed = perp_fixed * cylinder_radius
        v_fixed = wp.cross(axis, perp_fixed) * cylinder_radius

        # Stable tripod (120-degree spacing) in fixed orientation.
        c120 = float(-0.5)
        s120 = float(0.8660254)

        pt0 = cap_center + u_fixed
        d0 = wp.dot(pt0 - plane_pos, n)
        pos0 = pt0 - n * (d0 * 0.5)
        if ncontact < 4 and wp.length_sq(pos0 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d0
            contact_pos[ncontact] = pos0
            ncontact += 1

        pt1 = cap_center + c120 * u_fixed + s120 * v_fixed
        d1 = wp.dot(pt1 - plane_pos, n)
        pos1 = pt1 - n * (d1 * 0.5)
        if ncontact < 4 and wp.length_sq(pos1 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d1
            contact_pos[ncontact] = pos1
            ncontact += 1

        pt2 = cap_center + c120 * u_fixed - s120 * v_fixed
        d2 = wp.dot(pt2 - plane_pos, n)
        pos2 = pt2 - n * (d2 * 0.5)
        if ncontact < 4 and wp.length_sq(pos2 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d2
            contact_pos[ncontact] = pos2
            ncontact += 1

    else:
        # Rolling mode: side generators plus the cap-rim point facing the plane.
        perp_roll = wp.where(has_align, perp_align, perp_fixed)
        u = perp_roll * cylinder_radius
        v = wp.cross(axis, perp_roll) * cylinder_radius

        # Candidate 0: top side generator (+u)
        pt = cylinder_pos + axis * cylinder_half_height + u
        d = wp.dot(pt - plane_pos, n)
        pos = pt - n * (d * 0.5)
        if ncontact < 4 and wp.length_sq(pos - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d
            contact_pos[ncontact] = pos
            ncontact += 1

        # Candidate 1: bottom side generator (+u)
        pt = cylinder_pos - axis * cylinder_half_height + u
        d = wp.dot(pt - plane_pos, n)
        pos = pt - n * (d * 0.5)
        if ncontact < 4 and wp.length_sq(pos - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d
            contact_pos[ncontact] = pos
            ncontact += 1

        # Keep only the cap-rim point that faces the plane.
        pt_pos_v = cap_center + v
        d_pos_v = wp.dot(pt_pos_v - plane_pos, n)
        pt_neg_v = cap_center - v
        d_neg_v = wp.dot(pt_neg_v - plane_pos, n)
        use_pos_v = d_pos_v <= d_neg_v
        pt = wp.where(use_pos_v, pt_pos_v, pt_neg_v)
        d = wp.where(use_pos_v, d_pos_v, d_neg_v)
        pos = pt - n * (d * 0.5)
        if ncontact < 4 and wp.length_sq(pos - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d
            contact_pos[ncontact] = pos
            ncontact += 1

    return contact_dist, contact_pos, n


@wp.func
def collide_sphere_box(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-box collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      box_pos: Center position of the box
      box_rot: Rotation matrix of the box
      box_size: Half-extents of the box along each axis

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward box)
    """

    center = wp.transpose(box_rot) @ (sphere_pos - box_pos)

    clamped = wp.max(-box_size, wp.min(box_size, center))
    clamped_dir, dist = normalize_with_norm(clamped - center)

    # sphere center inside box (use robust epsilon for numerical stability across platforms)
    if dist <= 1e-6:
        closest = 2.0 * (box_size[0] + box_size[1] + box_size[2])
        k = wp.int32(0)
        for i in range(6):
            face_dist = wp.abs(
                wp.where(i % 2, 1.0, -1.0) * box_size[i // 2] - center[i // 2]
            )
            if closest > face_dist:
                closest = face_dist
                k = i

        nearest = wp.vec3(0.0)
        nearest[k // 2] = wp.where(k % 2, -1.0, 1.0)
        pos = center + nearest * (sphere_radius - closest) / 2.0
        contact_normal = box_rot @ nearest
        contact_distance = -closest - sphere_radius

    else:
        deepest = center + clamped_dir * sphere_radius
        pos = 0.5 * (clamped + deepest)
        contact_normal = box_rot @ clamped_dir
        contact_distance = dist - sphere_radius

    contact_position = box_pos + box_rot @ pos

    return contact_distance, contact_position, contact_normal
