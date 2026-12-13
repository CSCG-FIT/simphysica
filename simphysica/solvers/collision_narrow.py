# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the local rigid narrow phase for primitive and convex shape pairs.

Ported from Newton geometry/narrow_phase.py and sim/collide.py (write_contact)
for the configuration ``collision_pipeline`` admits (no heightfields, no
hydroelastic pairs, no per-contact shape properties, no contact sort keys).
The primitive kernel keeps Newton's routing: type-sorted pairs, analytic
primitive contacts, mesh pairs forwarded unchanged to the mesh pipeline
buffers, and all remaining convex pairs to GJK/MPR. ``collision_pipeline``
launches these kernels over its narrow-phase buffers. Contact batches that
would exceed capacity still advance the counter without writing, so overflow
remains visible to the verification kernel and the solver.
"""

from __future__ import annotations

from typing import Any

import warp as wp
from newton import GeoType

from .collision_contact_data import (
    ContactData,
    ContactWriterData,
    contact_passes_gap_check,
)
from .collision_core import (
    check_infinite_plane_bsphere_overlap,
    compute_bounding_sphere_from_aabb,
    create_find_contacts,
)
from .collision_primitive import (
    MAXVAL,
    collide_capsule_capsule,
    collide_plane_box,
    collide_plane_capsule,
    collide_plane_cylinder,
    collide_plane_ellipsoid,
    collide_plane_sphere,
    collide_sphere_box,
    collide_sphere_capsule,
    collide_sphere_cylinder,
    collide_sphere_sphere,
)
from .collision_support import extract_shape_data

# newton.geometry.contact_reduction_global.HASHTABLE_WARN_LOAD_PERCENT
HASHTABLE_WARN_LOAD_PERCENT = 80


@wp.func
def write_contact(
    contact_data: ContactData,
    writer_data: ContactWriterData,
    output_index: int,
):
    """
    Write a contact to the output arrays using ContactData and ContactWriterData.

    Args:
        contact_data: ContactData struct containing contact information
        writer_data: ContactWriterData struct containing body info and output arrays
        output_index: If -1, use atomic_add to get the next available index if contact distance is less than margin. If >= 0, use this index directly and skip margin check.
    """
    total_separation_needed = (
        contact_data.radius_eff_a
        + contact_data.radius_eff_b
        + contact_data.margin_a
        + contact_data.margin_b
    )

    offset_mag_a = contact_data.radius_eff_a + contact_data.margin_a
    offset_mag_b = contact_data.radius_eff_b + contact_data.margin_b

    # Distance calculation matching box_plane_collision
    contact_normal_a_to_b = wp.normalize(contact_data.contact_normal_a_to_b)

    a_contact_world = contact_data.contact_point_center - contact_normal_a_to_b * (
        0.5 * contact_data.contact_distance + contact_data.radius_eff_a
    )
    b_contact_world = contact_data.contact_point_center + contact_normal_a_to_b * (
        0.5 * contact_data.contact_distance + contact_data.radius_eff_b
    )

    diff = b_contact_world - a_contact_world
    distance = wp.dot(diff, contact_normal_a_to_b)
    d = distance - total_separation_needed

    # Use per-shape contact gaps (sum of both shapes)
    gap_a = writer_data.shape_gap[contact_data.shape_a]
    gap_b = writer_data.shape_gap[contact_data.shape_b]
    contact_gap = gap_a + gap_b

    index = output_index

    if index < 0:
        # compute index using atomic counter
        if d > contact_gap:
            return
        index = wp.atomic_add(writer_data.contact_count, 0, 1)
    if index >= writer_data.contact_max:
        return

    writer_data.out_shape0[index] = contact_data.shape_a
    writer_data.out_shape1[index] = contact_data.shape_b

    # Get body indices for the shapes
    body0 = writer_data.shape_body[contact_data.shape_a]
    body1 = writer_data.shape_body[contact_data.shape_b]

    # Compute body inverse transforms
    X_bw_a = (
        wp.transform_identity()
        if body0 == -1
        else wp.transform_inverse(writer_data.body_q[body0])
    )
    X_bw_b = (
        wp.transform_identity()
        if body1 == -1
        else wp.transform_inverse(writer_data.body_q[body1])
    )

    # Contact points are stored in body frames
    writer_data.out_point0[index] = wp.transform_point(X_bw_a, a_contact_world)
    writer_data.out_point1[index] = wp.transform_point(X_bw_b, b_contact_world)

    contact_normal = contact_normal_a_to_b

    # Offsets in body frames (offset0 points toward B, offset1 points toward A)
    writer_data.out_offset0[index] = wp.transform_vector(
        X_bw_a, offset_mag_a * contact_normal
    )
    writer_data.out_offset1[index] = wp.transform_vector(
        X_bw_b, -offset_mag_b * contact_normal
    )

    writer_data.out_normal[index] = contact_normal
    writer_data.out_margin0[index] = offset_mag_a
    writer_data.out_margin1[index] = offset_mag_b
    writer_data.out_tids[index] = 0  # tid not available in this context


def create_narrow_phase_primitive_kernel(writer_func: Any):
    """
    Create a kernel for fast analytical collision detection of primitive shapes.

    This kernel handles lightweight primitive pairs (sphere-sphere, sphere-capsule,
    capsule-capsule, plane-sphere, plane-capsule) using direct analytical formulas
    instead of iterative GJK/MPR. Remaining pairs are routed to specialized buffers
    for mesh handling or to the GJK/MPR kernel for complex convex pairs.

    Args:
        writer_func: Contact writer function (e.g., write_contact_simple)

    Returns:
        A warp kernel for primitive collision detection
    """
    _module = f"solver_narrow_phase_primitive_{writer_func.__name__}"

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_primitive_kernel(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.uint64],
        shape_gap: wp.array[float],
        shape_sdf_index: wp.array[wp.int32],
        shape_edge_range: wp.array[wp.vec2i],
        writer_data: Any,
        total_num_threads: int,
        # Output: pairs that need GJK/MPR processing
        gjk_candidate_pairs: wp.array[wp.vec2i],
        gjk_candidate_pairs_count: wp.array[int],
        # Output: mesh collision pairs (for mesh processing)
        shape_pairs_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_count: wp.array[int],
        # Output: mesh-plane collision pairs
        shape_pairs_mesh_plane: wp.array[wp.vec2i],
        shape_pairs_mesh_plane_cumsum: wp.array[int],
        shape_pairs_mesh_plane_count: wp.array[int],
        mesh_plane_vertex_total_count: wp.array[int],
        # Output: mesh-mesh collision pairs
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
    ):
        """
        Fast narrow phase kernel for primitive shape collisions.

        Handles sphere-sphere, sphere-capsule, capsule-capsule, plane-sphere, and
        plane-capsule collisions analytically. Routes mesh pairs and complex convex
        pairs to specialized processing pipelines.
        """
        tid = wp.tid()

        num_work_items = wp.min(candidate_pair.shape[0], candidate_pair_count[0])

        # Early exit if no work
        if num_work_items == 0:
            return

        for t in range(tid, num_work_items, total_num_threads):
            # Get shape pair
            pair = candidate_pair[t]
            shape_a = pair[0]
            shape_b = pair[1]

            # Safety: ignore self-collision and invalid pairs
            if shape_a == shape_b or shape_a < 0 or shape_b < 0:
                continue

            # Get shape types
            type_a = shape_types[shape_a]
            type_b = shape_types[shape_b]

            # Sort shapes by type to ensure consistent collision handling order
            if type_a > type_b:
                shape_a, shape_b = shape_b, shape_a
                type_a, type_b = type_b, type_a

            # Get shape data
            data_a = shape_data[shape_a]
            data_b = shape_data[shape_b]
            scale_a = wp.vec3(data_a[0], data_a[1], data_a[2])
            scale_b = wp.vec3(data_b[0], data_b[1], data_b[2])
            margin_offset_a = data_a[3]
            margin_offset_b = data_b[3]

            # Get transforms
            X_a = shape_transform[shape_a]
            X_b = shape_transform[shape_b]
            pos_a = wp.transform_get_translation(X_a)
            pos_b = wp.transform_get_translation(X_b)
            quat_a = wp.transform_get_rotation(X_a)
            quat_b = wp.transform_get_rotation(X_b)
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            # =====================================================================
            # Route mesh pairs to specialized buffers
            # =====================================================================
            is_mesh_a = type_a == GeoType.MESH
            is_mesh_b = type_b == GeoType.MESH
            is_box_a = type_a == GeoType.BOX
            is_box_b = type_b == GeoType.BOX
            is_plane_a = type_a == GeoType.PLANE
            is_infinite_plane_a = is_plane_a and (
                scale_a[0] == 0.0 and scale_a[1] == 0.0
            )
            has_sdf_edges_a = (
                shape_sdf_index[shape_a] >= 0 and shape_edge_range[shape_a][1] > 0
            )
            has_sdf_edges_b = (
                shape_sdf_index[shape_b] >= 0 and shape_edge_range[shape_b][1] > 0
            )

            # Existing mesh-mesh pairs keep their legacy SDF/BVH fallback
            # behavior. New planar SDF cases require both shapes to have
            # texture SDF data and edges; otherwise the old routing is cheaper.
            # Keep box-box on its existing GJK/MPR path even when SDFs are
            # present. The output buffer must exist for the SDF edge route.
            if (is_mesh_a and is_mesh_b) or (
                shape_pairs_mesh_mesh.shape[0] > 0
                and has_sdf_edges_a
                and has_sdf_edges_b
                and not (is_box_a and is_box_b)
            ):
                idx = wp.atomic_add(shape_pairs_mesh_mesh_count, 0, 1)
                if idx < shape_pairs_mesh_mesh.shape[0]:
                    shape_pairs_mesh_mesh[idx] = wp.vec2i(shape_a, shape_b)
                continue

            # Mesh-plane collision (infinite plane only)
            if is_infinite_plane_a and is_mesh_b:
                mesh_id = shape_source[shape_b]
                if mesh_id != wp.uint64(0):
                    mesh_obj = wp.mesh_get(mesh_id)
                    vertex_count = mesh_obj.points.shape[0]
                    mesh_plane_idx = wp.atomic_add(shape_pairs_mesh_plane_count, 0, 1)
                    if mesh_plane_idx < shape_pairs_mesh_plane.shape[0]:
                        # Store (mesh, plane)
                        shape_pairs_mesh_plane[mesh_plane_idx] = wp.vec2i(
                            shape_b, shape_a
                        )
                        cumulative_count_before = wp.atomic_add(
                            mesh_plane_vertex_total_count, 0, vertex_count
                        )
                        shape_pairs_mesh_plane_cumsum[mesh_plane_idx] = (
                            cumulative_count_before + vertex_count
                        )
                continue

            # Mesh-convex collision
            if is_mesh_a or is_mesh_b:
                idx = wp.atomic_add(shape_pairs_mesh_count, 0, 1)
                if idx < shape_pairs_mesh.shape[0]:
                    shape_pairs_mesh[idx] = wp.vec2i(shape_a, shape_b)
                continue

            # =====================================================================
            # Handle lightweight primitives analytically
            # =====================================================================
            is_sphere_a = type_a == GeoType.SPHERE
            is_sphere_b = type_b == GeoType.SPHERE
            is_capsule_a = type_a == GeoType.CAPSULE
            is_capsule_b = type_b == GeoType.CAPSULE
            is_ellipsoid_b = type_b == GeoType.ELLIPSOID
            is_cylinder_b = type_b == GeoType.CYLINDER
            is_box_b = type_b == GeoType.BOX

            # Compute effective radii for spheres and capsules
            # (radius that can be represented as Minkowski sum with a sphere)
            radius_eff_a = float(0.0)
            radius_eff_b = float(0.0)
            if is_sphere_a or is_capsule_a:
                radius_eff_a = scale_a[0]
            if is_sphere_b or is_capsule_b:
                radius_eff_b = scale_b[0]

            # Initialize contact result storage (up to 4 contacts).
            # Distances default to MAXVAL so unused slots are automatically
            # excluded by the unified num_contacts count after the if/elif chain.
            contact_dist_0 = float(MAXVAL)
            contact_dist_1 = float(MAXVAL)
            contact_dist_2 = float(MAXVAL)
            contact_dist_3 = float(MAXVAL)
            contact_pos_0 = wp.vec3()
            contact_pos_1 = wp.vec3()
            contact_pos_2 = wp.vec3()
            contact_pos_3 = wp.vec3()
            contact_normal = wp.vec3()

            # -----------------------------------------------------------------
            # Plane-Sphere collision (type_a=PLANE=0, type_b=SPHERE=2)
            # -----------------------------------------------------------------
            if is_plane_a and is_sphere_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                sphere_radius = scale_b[0]
                contact_dist_0, contact_pos_0 = collide_plane_sphere(
                    plane_normal, pos_a, pos_b, sphere_radius
                )
                contact_normal = plane_normal

            # -----------------------------------------------------------------
            # Plane-Ellipsoid collision (type_a=PLANE=0, type_b=ELLIPSOID=4)
            # Produces 1 contact
            # -----------------------------------------------------------------
            elif is_plane_a and is_ellipsoid_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                ellipsoid_rot = wp.quat_to_matrix(quat_b)
                ellipsoid_size = scale_b
                contact_dist_0, contact_pos_0, contact_normal = collide_plane_ellipsoid(
                    plane_normal, pos_a, pos_b, ellipsoid_rot, ellipsoid_size
                )

            # -----------------------------------------------------------------
            # Plane-Box collision (type_a=PLANE=0, type_b=BOX=6)
            # Produces up to 4 contacts
            # -----------------------------------------------------------------
            elif is_plane_a and is_box_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                box_rot = wp.quat_to_matrix(quat_b)
                box_size = scale_b

                dists4_box, positions4_box, contact_normal = collide_plane_box(
                    plane_normal, pos_a, pos_b, box_rot, box_size, gap_sum
                )

                contact_dist_0 = dists4_box[0]
                contact_dist_1 = dists4_box[1]
                contact_dist_2 = dists4_box[2]
                contact_dist_3 = dists4_box[3]
                contact_pos_0 = wp.vec3(
                    positions4_box[0, 0], positions4_box[0, 1], positions4_box[0, 2]
                )
                contact_pos_1 = wp.vec3(
                    positions4_box[1, 0], positions4_box[1, 1], positions4_box[1, 2]
                )
                contact_pos_2 = wp.vec3(
                    positions4_box[2, 0], positions4_box[2, 1], positions4_box[2, 2]
                )
                contact_pos_3 = wp.vec3(
                    positions4_box[3, 0], positions4_box[3, 1], positions4_box[3, 2]
                )

            # -----------------------------------------------------------------
            # Sphere-Sphere collision (type_a=SPHERE=2, type_b=SPHERE=2)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_sphere_b:
                radius_a = scale_a[0]
                radius_b = scale_b[0]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_sphere(
                    pos_a, radius_a, pos_b, radius_b
                )

            # -----------------------------------------------------------------
            # Plane-Capsule collision (type_a=PLANE=0, type_b=CAPSULE=3)
            # Produces 2 contacts (both share same normal)
            # -----------------------------------------------------------------
            elif is_plane_a and is_capsule_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                capsule_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                capsule_radius = scale_b[0]
                capsule_half_length = scale_b[1]

                dists, positions, _frame = collide_plane_capsule(
                    plane_normal,
                    pos_a,
                    pos_b,
                    capsule_axis,
                    capsule_radius,
                    capsule_half_length,
                )

                contact_dist_0 = dists[0]
                contact_dist_1 = dists[1]
                contact_pos_0 = wp.vec3(
                    positions[0, 0], positions[0, 1], positions[0, 2]
                )
                contact_pos_1 = wp.vec3(
                    positions[1, 0], positions[1, 1], positions[1, 2]
                )
                contact_normal = plane_normal

            # -----------------------------------------------------------------
            # Plane-Cylinder collision (type_a=PLANE=0, type_b=CYLINDER=5)
            # Produces up to 4 contacts
            # -----------------------------------------------------------------
            elif is_plane_a and is_cylinder_b:
                plane_normal = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                cylinder_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                cylinder_radius = scale_b[0]
                cylinder_half_height = scale_b[1]

                dists4, positions4, contact_normal = collide_plane_cylinder(
                    plane_normal,
                    pos_a,
                    pos_b,
                    cylinder_axis,
                    cylinder_radius,
                    cylinder_half_height,
                )

                contact_dist_0 = dists4[0]
                contact_dist_1 = dists4[1]
                contact_dist_2 = dists4[2]
                contact_dist_3 = dists4[3]
                contact_pos_0 = wp.vec3(
                    positions4[0, 0], positions4[0, 1], positions4[0, 2]
                )
                contact_pos_1 = wp.vec3(
                    positions4[1, 0], positions4[1, 1], positions4[1, 2]
                )
                contact_pos_2 = wp.vec3(
                    positions4[2, 0], positions4[2, 1], positions4[2, 2]
                )
                contact_pos_3 = wp.vec3(
                    positions4[3, 0], positions4[3, 1], positions4[3, 2]
                )

            # -----------------------------------------------------------------
            # Sphere-Capsule collision (type_a=SPHERE=2, type_b=CAPSULE=3)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_capsule_b:
                sphere_radius = scale_a[0]
                capsule_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                capsule_radius = scale_b[0]
                capsule_half_length = scale_b[1]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_capsule(
                    pos_a,
                    sphere_radius,
                    pos_b,
                    capsule_axis,
                    capsule_radius,
                    capsule_half_length,
                )

            # -----------------------------------------------------------------
            # Capsule-Capsule collision (type_a=CAPSULE=3, type_b=CAPSULE=3)
            # Produces 1 contact (non-parallel) or 2 contacts (parallel axes)
            # -----------------------------------------------------------------
            elif is_capsule_a and is_capsule_b:
                axis_a = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
                axis_b = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                radius_a = scale_a[0]
                half_length_a = scale_a[1]
                radius_b = scale_b[0]
                half_length_b = scale_b[1]

                dists, positions, contact_normal = collide_capsule_capsule(
                    pos_a,
                    axis_a,
                    radius_a,
                    half_length_a,
                    pos_b,
                    axis_b,
                    radius_b,
                    half_length_b,
                )

                contact_dist_0 = dists[0]
                contact_pos_0 = wp.vec3(
                    positions[0, 0], positions[0, 1], positions[0, 2]
                )
                contact_dist_1 = dists[1]
                contact_pos_1 = wp.vec3(
                    positions[1, 0], positions[1, 1], positions[1, 2]
                )

            # -----------------------------------------------------------------
            # Sphere-Cylinder collision (type_a=SPHERE=2, type_b=CYLINDER=5)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_cylinder_b:
                sphere_radius = scale_a[0]
                cylinder_axis = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))
                cylinder_radius = scale_b[0]
                cylinder_half_height = scale_b[1]
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_cylinder(
                    pos_a,
                    sphere_radius,
                    pos_b,
                    cylinder_axis,
                    cylinder_radius,
                    cylinder_half_height,
                )

            # -----------------------------------------------------------------
            # Sphere-Box collision (type_a=SPHERE=2, type_b=BOX=6)
            # -----------------------------------------------------------------
            elif is_sphere_a and is_box_b:
                sphere_radius = scale_a[0]
                box_rot = wp.quat_to_matrix(quat_b)
                box_size = scale_b
                contact_dist_0, contact_pos_0, contact_normal = collide_sphere_box(
                    pos_a, sphere_radius, pos_b, box_rot, box_size
                )

            # =====================================================================
            # Write all contacts (single write block for 0 to 4 contacts)
            # =====================================================================
            num_contacts = (
                int(contact_dist_0 < MAXVAL)
                + int(contact_dist_1 < MAXVAL)
                + int(contact_dist_2 < MAXVAL)
                + int(contact_dist_3 < MAXVAL)
            )
            if num_contacts > 0:
                # Prepare contact data (shared fields for both contacts)
                contact_data = ContactData()
                contact_data.contact_normal_a_to_b = contact_normal
                contact_data.radius_eff_a = radius_eff_a
                contact_data.radius_eff_b = radius_eff_b
                contact_data.margin_a = margin_offset_a
                contact_data.margin_b = margin_offset_b
                contact_data.shape_a = shape_a
                contact_data.shape_b = shape_b
                contact_data.gap_sum = gap_sum

                # Check margin for all possible contacts
                contact_0_valid = False
                if contact_dist_0 < MAXVAL:
                    contact_data.contact_point_center = contact_pos_0
                    contact_data.contact_distance = contact_dist_0
                    contact_0_valid = contact_passes_gap_check(contact_data)

                contact_1_valid = False
                if contact_dist_1 < MAXVAL:
                    contact_data.contact_point_center = contact_pos_1
                    contact_data.contact_distance = contact_dist_1
                    contact_1_valid = contact_passes_gap_check(contact_data)

                contact_2_valid = False
                if contact_dist_2 < MAXVAL:
                    contact_data.contact_point_center = contact_pos_2
                    contact_data.contact_distance = contact_dist_2
                    contact_2_valid = contact_passes_gap_check(contact_data)

                contact_3_valid = False
                if contact_dist_3 < MAXVAL:
                    contact_data.contact_point_center = contact_pos_3
                    contact_data.contact_distance = contact_dist_3
                    contact_3_valid = contact_passes_gap_check(contact_data)

                # Count valid contacts and allocate consecutive indices
                num_valid = (
                    int(contact_0_valid)
                    + int(contact_1_valid)
                    + int(contact_2_valid)
                    + int(contact_3_valid)
                )
                if num_valid > 0:
                    base_index = wp.atomic_add(writer_data.contact_count, 0, num_valid)
                    # Do not invoke the writer callback for overflowing batches.
                    # This keeps user-provided writers safe while still preserving
                    # overflow visibility via contact_count > contact_max.
                    if base_index + num_valid > writer_data.contact_max:
                        continue

                    # Write first contact if valid
                    if contact_0_valid:
                        contact_data.contact_point_center = contact_pos_0
                        contact_data.contact_distance = contact_dist_0
                        contact_data.sort_sub_key = 0
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write second contact if valid
                    if contact_1_valid:
                        contact_data.contact_point_center = contact_pos_1
                        contact_data.contact_distance = contact_dist_1
                        contact_data.sort_sub_key = 1
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write third contact if valid
                    if contact_2_valid:
                        contact_data.contact_point_center = contact_pos_2
                        contact_data.contact_distance = contact_dist_2
                        contact_data.sort_sub_key = 2
                        writer_func(contact_data, writer_data, base_index)
                        base_index += 1

                    # Write fourth contact if valid
                    if contact_3_valid:
                        contact_data.contact_point_center = contact_pos_3
                        contact_data.contact_distance = contact_dist_3
                        contact_data.sort_sub_key = 3
                        writer_func(contact_data, writer_data, base_index)

                continue

            # =====================================================================
            # Route remaining pairs to GJK/MPR kernel
            # =====================================================================
            idx = wp.atomic_add(gjk_candidate_pairs_count, 0, 1)
            if idx < gjk_candidate_pairs.shape[0]:
                gjk_candidate_pairs[idx] = wp.vec2i(shape_a, shape_b)

    return narrow_phase_primitive_kernel


def create_narrow_phase_kernel_gjk_mpr(
    writer_func: Any,
    support_func: Any = None,
    post_process_contact: Any = None,
    lanes: int = 1,
):
    """
    Create a GJK/MPR narrow phase kernel for complex convex shape collisions.

    This kernel is called AFTER the primitive kernel has already:
    - Sorted pairs by type (type_a <= type_b)
    - Routed mesh pairs to specialized buffers
    - Handled primitive collisions analytically

    The remaining pairs are complex convex-convex (plane-box, plane-cylinder,
    plane-cone, box-box, cylinder-cylinder, etc.) that need GJK/MPR. Infinite
    plane pairs use the broad phase's AABBs for the bounding-sphere check.

    ``lanes`` threads share one pair: 1 is Newton's kernel, 32 the
    warp-cooperative variant (``cooperative_convex``), whose pair index and
    stride are divided by 32 and whose support/writer functions are
    lane-aware.
    """
    _sf = support_func.__name__ if support_func is not None else "default"
    _ppc = (
        post_process_contact.__name__ if post_process_contact is not None else "default"
    )
    _module = f"solver_narrow_phase_gjk_mpr_{lanes}_{writer_func.__name__}_{_sf}_{_ppc}"

    @wp.kernel(enable_backward=False, module=_module)
    def narrow_phase_kernel_gjk_mpr(
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.uint64],
        shape_gap: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        writer_data: Any,
        total_num_threads: int,
    ):
        """
        GJK/MPR collision detection for complex convex pairs.

        Pairs arrive pre-sorted (type_a <= type_b) and pre-filtered
        (no meshes, no simple primitives).
        """
        tid = wp.tid() // wp.static(lanes)

        num_work_items = wp.min(candidate_pair.shape[0], candidate_pair_count[0])

        # Early exit if no work (fast path for primitive-only scenes)
        if num_work_items == 0:
            return

        for t in range(tid, num_work_items, total_num_threads // wp.static(lanes)):
            # Get shape pair (already sorted by primitive kernel)
            pair = candidate_pair[t]
            shape_a = pair[0]
            shape_b = pair[1]

            # Safety checks
            if shape_a == shape_b or shape_a < 0 or shape_b < 0:
                continue

            # Get shape types (already sorted: type_a <= type_b)
            type_a = shape_types[shape_a]
            type_b = shape_types[shape_b]

            # Extract shape data
            pos_a, quat_a, shape_data_a, scale_a, margin_offset_a = extract_shape_data(
                shape_a, shape_transform, shape_types, shape_data, shape_source
            )
            pos_b, quat_b, shape_data_b, scale_b, margin_offset_b = extract_shape_data(
                shape_b, shape_transform, shape_types, shape_data, shape_source
            )

            # Check for infinite planes
            is_infinite_plane_a = (type_a == GeoType.PLANE) and (
                scale_a[0] == 0.0 and scale_a[1] == 0.0
            )
            is_infinite_plane_b = (type_b == GeoType.PLANE) and (
                scale_b[0] == 0.0 and scale_b[1] == 0.0
            )

            # Early exit: both infinite planes can't collide
            if is_infinite_plane_a and is_infinite_plane_b:
                continue

            # Bounding sphere check is only needed for infinite plane pairs.
            # For non-plane pairs with external AABBs, SAP already verified AABB overlap.
            bsphere_radius_a = float(0.0)
            bsphere_radius_b = float(0.0)
            has_infinite_plane = is_infinite_plane_a or is_infinite_plane_b

            if has_infinite_plane:
                aabb_a_lower = shape_aabb_lower[shape_a]
                aabb_a_upper = shape_aabb_upper[shape_a]
                aabb_b_lower = shape_aabb_lower[shape_b]
                aabb_b_upper = shape_aabb_upper[shape_b]

                # Compute bounding spheres and check for overlap (early rejection)
                bsphere_center_a, bsphere_radius_a = compute_bounding_sphere_from_aabb(
                    aabb_a_lower, aabb_a_upper
                )
                bsphere_center_b, bsphere_radius_b = compute_bounding_sphere_from_aabb(
                    aabb_b_lower, aabb_b_upper
                )

                if not check_infinite_plane_bsphere_overlap(
                    shape_data_a,
                    shape_data_b,
                    pos_a,
                    pos_b,
                    quat_a,
                    quat_b,
                    bsphere_center_a,
                    bsphere_center_b,
                    bsphere_radius_a,
                    bsphere_radius_b,
                ):
                    continue

            # Compute pairwise gap sum for contact detection
            gap_a = shape_gap[shape_a]
            gap_b = shape_gap[shape_b]
            gap_sum = gap_a + gap_b

            # Find and write contacts using GJK/MPR
            wp.static(
                create_find_contacts(
                    writer_func,
                    support_func=support_func,
                    post_process_contact=post_process_contact,
                )
            )(
                pos_a,
                pos_b,
                quat_a,
                quat_b,
                shape_data_a,
                shape_data_b,
                is_infinite_plane_a,
                is_infinite_plane_b,
                bsphere_radius_a,
                bsphere_radius_b,
                gap_sum,
                shape_a,
                shape_b,
                margin_offset_a,
                margin_offset_b,
                writer_data,
            )

    return narrow_phase_kernel_gjk_mpr


@wp.kernel(enable_backward=False)
def verify_narrow_phase_buffers(
    broad_phase_count: wp.array[int],
    max_broad_phase: int,
    gjk_count: wp.array[int],
    max_gjk: int,
    mesh_count: wp.array[int],
    max_mesh: int,
    triangle_count: wp.array[int],
    max_triangle: int,
    mesh_plane_count: wp.array[int],
    max_mesh_plane: int,
    mesh_mesh_count: wp.array[int],
    max_mesh_mesh: int,
    contact_count: wp.array[int],
    max_contacts: int,
    reduction_ht_active_slots: wp.array[int],
    reduction_ht_capacity: int,
    reduction_ht_insert_failures: wp.array[int],
    reduction_ht_warn_load_percent: int,
):
    """Check for buffer overflows in the collision pipeline."""
    if broad_phase_count[0] > max_broad_phase:
        wp.printf(
            "Warning: Broad phase pair buffer overflowed %d > %d.\n",
            broad_phase_count[0],
            max_broad_phase,
        )
    if gjk_count[0] > max_gjk:
        wp.printf(
            "Warning: GJK candidate pair buffer overflowed %d > %d.\n",
            gjk_count[0],
            max_gjk,
        )
    if mesh_count:
        if mesh_count[0] > max_mesh:
            wp.printf(
                "Warning: Mesh-convex shape pair buffer overflowed %d > %d.\n",
                mesh_count[0],
                max_mesh,
            )
    if triangle_count:
        if triangle_count[0] > max_triangle:
            wp.printf(
                "Warning: Triangle pair buffer overflowed %d > %d.\n",
                triangle_count[0],
                max_triangle,
            )
    if mesh_plane_count:
        if mesh_plane_count[0] > max_mesh_plane:
            wp.printf(
                "Warning: Mesh-plane shape pair buffer overflowed %d > %d.\n",
                mesh_plane_count[0],
                max_mesh_plane,
            )
    if mesh_mesh_count:
        if mesh_mesh_count[0] > max_mesh_mesh:
            wp.printf(
                "Warning: Mesh-mesh shape pair buffer overflowed %d > %d.\n",
                mesh_mesh_count[0],
                max_mesh_mesh,
            )
    if contact_count[0] > max_contacts:
        wp.printf(
            "Warning: Contact buffer overflowed %d > %d.\n",
            contact_count[0],
            max_contacts,
        )
    if reduction_ht_capacity > 0:
        reduction_ht_active_count = reduction_ht_active_slots[reduction_ht_capacity]
        if (
            reduction_ht_active_count * 100
            >= reduction_ht_capacity * reduction_ht_warn_load_percent
        ):
            wp.printf(
                "Warning: Contact reduction hashtable fill ratio exceeded %d%% (%d / %d). "
                "Increase contact_reduction_hashtable_size_factor or max_triangle_pairs.\n",
                reduction_ht_warn_load_percent,
                reduction_ht_active_count,
                reduction_ht_capacity,
            )
        if reduction_ht_insert_failures[0] > 0:
            wp.printf(
                "Warning: Contact reduction hashtable insert failures %d. "
                "Increase contact_reduction_hashtable_size_factor or max_triangle_pairs.\n",
                reduction_ht_insert_failures[0],
            )


def launch_verify(narrow, candidate_pair, candidate_pair_count, writer_data, device):
    """Launch the local overflow diagnostics over the narrow-phase counters."""
    reducer = narrow.global_contact_reducer
    if reducer is not None:
        ht_slots = reducer.hashtable.active_slots
        ht_capacity = reducer.hashtable.capacity
        ht_failures = reducer.ht_insert_failures
    else:
        ht_slots = ht_failures = narrow.gjk_candidate_pairs_count
        ht_capacity = 0

    def capacity(buffer):
        return buffer.shape[0] if buffer is not None else 0

    wp.launch(
        verify_narrow_phase_buffers,
        dim=[1],
        inputs=[
            candidate_pair_count,
            candidate_pair.shape[0],
            narrow.gjk_candidate_pairs_count,
            narrow.gjk_candidate_pairs.shape[0],
            narrow.shape_pairs_mesh_count,
            capacity(narrow.shape_pairs_mesh),
            narrow.triangle_pairs_count,
            capacity(narrow.triangle_pairs),
            narrow.shape_pairs_mesh_plane_count,
            capacity(narrow.shape_pairs_mesh_plane),
            narrow.shape_pairs_mesh_mesh_count,
            capacity(narrow.shape_pairs_mesh_mesh),
            writer_data.contact_count,
            writer_data.contact_max,
            ht_slots,
            ht_capacity,
            ht_failures,
            HASHTABLE_WARN_LOAD_PERCENT,
        ],
        device=device,
        record_tape=False,
    )
