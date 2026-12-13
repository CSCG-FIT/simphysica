# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Local Warp implementation of the collision kernel.

"""
Contact data structures for collision detection.

This module defines the core contact data structures used throughout the collision detection system.
"""

import warp as wp


@wp.struct
class ContactData:
    """
    Internal contact representation for collision detection.

    This struct stores contact information between two colliding shapes before conversion
    to solver-specific formats. It serves as an intermediate representation passed between
    collision detection algorithms and contact writer functions.

    Attributes:
        contact_point_center: Center point of the contact region in world space
        contact_normal_a_to_b: Unit normal vector pointing from shape A to shape B
        contact_distance: Signed distance between shapes (negative indicates penetration)
        radius_eff_a: Effective radius of shape A (for rounded shapes like spheres/capsules)
        radius_eff_b: Effective radius of shape B (for rounded shapes like spheres/capsules)
        margin_a: Collision surface margin offset for shape A
        margin_b: Collision surface margin offset for shape B
        shape_a: Index of the first shape in the collision pair
        shape_b: Index of the second shape in the collision pair
        gap_sum: Pairwise summed contact gap threshold that determines if a contact should be written
        sort_sub_key: Edge/triangle/vertex sub-key; the mesh reducer stores it as the
            contact fingerprint (Newton's deterministic sort keys are not built).
    """

    contact_point_center: wp.vec3
    contact_normal_a_to_b: wp.vec3
    contact_distance: float
    radius_eff_a: float
    radius_eff_b: float
    margin_a: float
    margin_b: float
    shape_a: int
    shape_b: int
    gap_sum: float
    sort_sub_key: int


@wp.func
def contact_passes_gap_check(
    contact_data: ContactData,
) -> bool:
    """
    Check if a contact passes the gap threshold check and should be written.

    Args:
        contact_data: ContactData struct containing contact information

    Returns:
        True if the contact distance is within the contact gap threshold, False otherwise
    """
    total_separation_needed = (
        contact_data.radius_eff_a
        + contact_data.radius_eff_b
        + contact_data.margin_a
        + contact_data.margin_b
    )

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

    return d <= contact_data.gap_sum


@wp.struct
class ContactWriterData:
    """Output buffers and body transforms used by contact-writing device functions."""

    contact_max: int
    body_q: wp.array[wp.transform]
    shape_body: wp.array[int]
    shape_gap: wp.array[float]
    contact_count: wp.array[int]
    out_shape0: wp.array[int]
    out_shape1: wp.array[int]
    out_point0: wp.array[wp.vec3]
    out_point1: wp.array[wp.vec3]
    out_offset0: wp.array[wp.vec3]
    out_offset1: wp.array[wp.vec3]
    out_normal: wp.array[wp.vec3]
    out_margin0: wp.array[float]
    out_margin1: wp.array[float]
    out_tids: wp.array[int]
    out_stiffness: wp.array[float]
    out_damping: wp.array[float]
    out_friction: wp.array[float]
    out_sort_key: wp.array[wp.int64]


@wp.struct
class GlobalContactReducerData:
    """Device buffers for global normal-binned contact reduction."""

    position_depth: wp.array[wp.vec4]
    normal: wp.array[wp.vec2]
    shape_pairs: wp.array[wp.vec2i]
    contact_count: wp.array[wp.int32]
    capacity: int
    contact_fingerprints: wp.array[wp.int32]
    contact_area: wp.array[wp.float32]
    contact_nbin_entry: wp.array[wp.int32]
    entry_k_eff: wp.array[wp.float32]
    agg_force: wp.array[wp.vec3]
    agg_depth_volume: wp.array[wp.vec3]
    weighted_pos_sum: wp.array[wp.vec3]
    weight_sum: wp.array[wp.float32]
    total_depth_reduced: wp.array[wp.float32]
    total_normal_reduced: wp.array[wp.vec3]
    ht_keys: wp.array[wp.uint64]
    ht_values: wp.array[wp.uint64]
    ht_active_slots: wp.array[wp.int32]
    ht_insert_failures: wp.array[wp.int32]
    ht_capacity: int
    ht_values_per_key: int
    deterministic: int
