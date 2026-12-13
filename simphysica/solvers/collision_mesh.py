# ruff: noqa: UP018
# Explicit casts declare mutable Warp kernel locals.
# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the local mesh contacts with global hashtable reduction.

Adapted from Newton geometry/narrow_phase.py (mesh-plane, mesh-triangle
midphase), sdf_contact.py (mesh-mesh SDF edge search), contact_reduction*.py
and hashtable.py (global reduction and export) and sdf_texture.py (hardware
texture SDF sampling). The supported configuration is the production one:
reduction on, fast (non-deterministic) value packing, no heightfields, no
hydroelastic pairs, Newton's ``write_contact`` writer and the
icosahedron/6-direction/100-voxel slot layout. Bins, keys, packed values,
buffer capacities, overflow counting, launch geometry and
``wp.utils.array_scan`` load balancing follow the pinned code.

Model construction builds the SDF textures; ``collision_buffers``
allocates the reducer and hashtable buffers and the routed pair lists. ``collision_pipeline`` launches this stage between the
local primitive/convex kernels and the buffer check; per-triangle GJK/MPR,
support maps and the contact writer are ``collision_narrow``'s ports.
"""

from typing import Any

import warp as wp
from newton import GeoType
from newton._src.geometry.sdf_texture import TextureSDFData

from .collision_contact_data import (
    ContactData,
    ContactWriterData,
    GlobalContactReducerData,
)
from .collision_core import (
    compute_tight_aabb_from_support,
    create_compute_gjk_mpr_contacts,
)
from .collision_narrow import write_contact
from .collision_support import (
    GenericShapeData,
    GeoTypeEx,
    SupportMapDataProvider,
    extract_shape_data,
    pack_mesh_ptr,
)

# Pinned reduction layout (icosahedron bins, contact_reduction.py).
NUM_NORMAL_BINS = 20
NUM_SPATIAL_DIRECTIONS = 6
NUM_VOXEL_DEPTH_SLOTS = 100
VALUES_PER_KEY = NUM_SPATIAL_DIRECTIONS + 1
BETA_THRESHOLD = 0.0001
MESH_SDF_BLOCK_DIM = 256
STACK_CAPACITY = 2 * MESH_SDF_BLOCK_DIM
SLOT_LINEAR = 0xFFFFFFFE

HASHTABLE_EMPTY_KEY = wp.constant(wp.uint64(0xFFFFFFFFFFFFFFFF))
HASH_MIX_MULTIPLIER = wp.constant(wp.uint64(0xFF51AFD7ED558CCD))
SHAPE_A_BITS = wp.constant(wp.uint64(27))
SHAPE_A_MASK = wp.constant(wp.uint64((1 << 27) - 1))
SHAPE_B_MASK = wp.constant(wp.uint64((1 << 28) - 1))
BIN_MASK = wp.constant(wp.uint64((1 << 8) - 1))

# fmt: off
_FACE_NORMALS = wp.types.matrix(shape=(NUM_NORMAL_BINS, 3), dtype=wp.float32)(
    0.49112338, 0.79465455, 0.35682216, -0.18759243, 0.79465450, 0.57735026,
    -0.60706190, 0.79465450, 0.0, -0.18759237, 0.79465450, -0.57735026,
    0.49112340, 0.79465455, -0.35682210,
    0.98224690, -0.18759257, 0.0, 0.79465440, 0.18759239, -0.57735030,
    0.30353096, -0.18759252, 0.93417233, 0.79465440, 0.18759243, 0.57735030,
    -0.79465450, -0.18759249, 0.57735030, -0.30353105, 0.18759243, 0.93417240,
    -0.79465440, -0.18759240, -0.57735030, -0.98224690, 0.18759254, 0.0,
    0.30353096, -0.18759250, -0.93417233, -0.30353084, 0.18759246, -0.93417240,
    0.18759249, -0.79465440, 0.57735026, -0.49112338, -0.79465450, 0.35682213,
    -0.49112338, -0.79465455, -0.35682213, 0.18759243, -0.79465440, -0.57735026,
    0.60706200, -0.79465440, 0.0,
)
# fmt: on
_exported_ids = wp.types.vector(length=VALUES_PER_KEY, dtype=wp.int32)


# --- Hashtable and slot values ---------------------------------------------


@wp.func
def _hash(key: wp.uint64, capacity_mask: int) -> int:
    h = key
    h = h ^ (h >> wp.uint64(33))
    h = h * HASH_MIX_MULTIPLIER
    h = h ^ (h >> wp.uint64(33))
    return int(h) & capacity_mask


@wp.func
def _find_or_insert(
    key: wp.uint64, keys: wp.array[wp.uint64], active_slots: wp.array[wp.int32]
) -> int:
    """Linear-probe insert; -1 once every slot was probed (table full)."""
    capacity = keys.shape[0]
    capacity_mask = capacity - 1
    idx = _hash(key, capacity_mask)
    for _i in range(capacity):
        stored_key = keys[idx]
        if stored_key == key:
            return idx
        if stored_key == HASHTABLE_EMPTY_KEY:
            old_key = wp.atomic_cas(keys, idx, HASHTABLE_EMPTY_KEY, key)
            if old_key == HASHTABLE_EMPTY_KEY:
                active_idx = wp.atomic_add(active_slots, capacity, 1)
                if active_idx < capacity:
                    active_slots[active_idx] = idx
                return idx
            elif old_key == key:
                return idx
        idx = (idx + 1) & capacity_mask
    return -1


@wp.func_native("""
uint32_t i = reinterpret_cast<uint32_t&>(f);
uint32_t mask = (uint32_t)(-(int)(i >> 31)) | 0x80000000;
return i ^ mask;
""")
def _float_flip(f: float) -> wp.uint32: ...


@wp.func_native("""
return static_cast<int32_t>(packed & 0xFFFFFFFFull);
""")
def _contact_id(packed: wp.uint64) -> int: ...


@wp.func
def _value(score: float, contact_id: int) -> wp.uint64:
    """(float_flip(score) << 32) | contact_id: atomic_max keeps the best score."""
    return (wp.uint64(_float_flip(score)) << wp.uint64(32)) | wp.uint64(contact_id)


@wp.func
def _spatial_value(score: float, is_inner: bool, contact_id: int) -> wp.uint64:
    priority = wp.uint64(0)
    if is_inner:
        priority = wp.uint64(1)
    score_bits = wp.uint64(_float_flip(score) >> wp.uint32(1))
    return (
        (priority << wp.uint64(63))
        | (score_bits << wp.uint64(32))
        | wp.uint64(contact_id)
    )


@wp.func
def _update_slot(
    entry: int, slot: int, value: wp.uint64, values: wp.array[wp.uint64], cap: int
):
    index = slot * cap + entry
    if values[index] < value:
        wp.atomic_max(values, index, value)


@wp.func
def _key(shape_a: int, shape_b: int, bin_id: int) -> wp.uint64:
    key = wp.uint64(shape_a) & SHAPE_A_MASK
    key = key | ((wp.uint64(shape_b) & SHAPE_B_MASK) << SHAPE_A_BITS)
    return key | ((wp.uint64(bin_id) & BIN_MASK) << wp.uint64(55))


@wp.func
def _normal_bin(normal: wp.vec3) -> int:
    # Icosahedron faces: 0-4 top cap, 5-14 equatorial belt, 15-19 bottom cap.
    up_dot = normal[1]
    if up_dot > 0.65:
        start_idx = 0
        end_idx = 5
    elif up_dot < -0.65:
        start_idx = 15
        end_idx = 20
    elif up_dot >= 0.0:
        start_idx = 0
        end_idx = 15
    else:
        start_idx = 5
        end_idx = 20
    best_slot = start_idx
    max_dot = wp.dot(normal, _FACE_NORMALS[start_idx])
    for i in range(start_idx + 1, end_idx):
        d = wp.dot(normal, _FACE_NORMALS[i])
        if d > max_dot:
            max_dot = d
            best_slot = i
    return best_slot


@wp.func
def _project_to_bin(bin_id: wp.int32, point: wp.vec3) -> wp.vec2:
    face_normal = _FACE_NORMALS[bin_id]
    if wp.abs(face_normal[1]) < 0.9:
        ref = wp.vec3(0.0, 1.0, 0.0)
    else:
        ref = wp.vec3(1.0, 0.0, 0.0)
    u = wp.normalize(ref - wp.dot(ref, face_normal) * face_normal)
    v = wp.cross(face_normal, u)
    return wp.vec2(wp.dot(point, u), wp.dot(point, v))


@wp.func
def _direction(dir_idx: int) -> wp.vec2:
    angle = float(dir_idx) * (2.0 * wp.pi / float(wp.static(NUM_SPATIAL_DIRECTIONS)))
    return wp.vec2(wp.cos(angle), wp.sin(angle))


@wp.func
def _voxel(pos: wp.vec3, lower: wp.vec3, upper: wp.vec3, res: wp.vec3i) -> int:
    size = upper - lower
    rel = wp.vec3(0.0, 0.0, 0.0)
    if size[0] > 1e-6:
        rel = wp.vec3((pos[0] - lower[0]) / size[0], rel[1], rel[2])
    if size[1] > 1e-6:
        rel = wp.vec3(rel[0], (pos[1] - lower[1]) / size[1], rel[2])
    if size[2] > 1e-6:
        rel = wp.vec3(rel[0], rel[1], (pos[2] - lower[2]) / size[2])
    nx = res[0]
    ny = res[1]
    nz = res[2]
    vx = wp.clamp(int(rel[0] * float(nx)), 0, nx - 1)
    vy = wp.clamp(int(rel[1] * float(ny)), 0, ny - 1)
    vz = wp.clamp(int(rel[2] * float(nz)), 0, nz - 1)
    return vx + vy * nx + vz * nx * ny


@wp.func
def _encode_oct(n: wp.vec3) -> wp.vec2:
    l1 = wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2])
    if l1 < 1.0e-20:
        return wp.vec2(0.0, 0.0)
    inv_l1 = 1.0 / l1
    ox = n[0] * inv_l1
    oy = n[1] * inv_l1
    oz = n[2] * inv_l1
    if oz < 0.0:
        sign_x = 1.0
        if ox < 0.0:
            sign_x = -1.0
        sign_y = 1.0
        if oy < 0.0:
            sign_y = -1.0
        new_x = (1.0 - wp.abs(oy)) * sign_x
        new_y = (1.0 - wp.abs(ox)) * sign_y
        ox = new_x
        oy = new_y
    return wp.vec2(ox, oy)


@wp.func
def _decode_oct(e: wp.vec2) -> wp.vec3:
    nz = 1.0 - wp.abs(e[0]) - wp.abs(e[1])
    nx = e[0]
    ny = e[1]
    if nz < 0.0:
        sign_x = 1.0
        if nx < 0.0:
            sign_x = -1.0
        sign_y = 1.0
        if ny < 0.0:
            sign_y = -1.0
        new_x = (1.0 - wp.abs(ny)) * sign_x
        new_y = (1.0 - wp.abs(nx)) * sign_y
        nx = new_x
        ny = new_y
    return wp.normalize(wp.vec3(nx, ny, nz))


# --- Reducer buffer ----------------------------------------------------------


@wp.func
def _buffer_contact(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    reducer_data: GlobalContactReducerData,
) -> int:
    # The counter keeps growing past capacity, so it also records drops.
    contact_id = wp.atomic_add(reducer_data.contact_count, 0, 1)
    if contact_id >= reducer_data.capacity:
        return -1
    reducer_data.position_depth[contact_id] = wp.vec4(
        position[0], position[1], position[2], depth
    )
    reducer_data.normal[contact_id] = _encode_oct(normal)
    reducer_data.shape_pairs[contact_id] = wp.vec2i(shape_a, shape_b)
    reducer_data.contact_fingerprints[contact_id] = fingerprint
    return contact_id


@wp.func
def write_contact_to_reducer(
    contact_data: Any, reducer_data: GlobalContactReducerData, output_index: int
):
    """Buffer only; hashtable registration is a separate pass."""
    _buffer_contact(
        contact_data.shape_a,
        contact_data.shape_b,
        contact_data.contact_point_center,
        contact_data.contact_normal_a_to_b,
        contact_data.contact_distance,
        contact_data.sort_sub_key,
        reducer_data,
    )


@wp.func
def _reduce_buffered(
    contact_id: int,
    reducer_data: GlobalContactReducerData,
    beta: float,
    shape_transform: wp.array[wp.transform],
    aabb_lower_arr: wp.array[wp.vec3],
    aabb_upper_arr: wp.array[wp.vec3],
    voxel_res_arr: wp.array[wp.vec3i],
):
    pd = reducer_data.position_depth[contact_id]
    normal = _decode_oct(reducer_data.normal[contact_id])
    pair = reducer_data.shape_pairs[contact_id]
    position = wp.vec3(pd[0], pd[1], pd[2])
    depth = pd[3]
    shape_a = pair[0]
    shape_b = pair[1]
    aabb_lower = aabb_lower_arr[shape_a]
    aabb_upper = aabb_upper_arr[shape_a]
    cap = reducer_data.ht_capacity

    # Normal bin: spatial extremes below the scale-relative beta, max depth.
    bin_id = _normal_bin(normal)
    pos_2d = _project_to_bin(bin_id, position)
    entry = _find_or_insert(
        _key(shape_a, shape_b, bin_id),
        reducer_data.ht_keys,
        reducer_data.ht_active_slots,
    )
    if entry >= 0:
        use_beta = depth < beta * wp.length(aabb_upper - aabb_lower)
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            if use_beta:
                score = wp.dot(pos_2d, _direction(dir_i))
                _update_slot(
                    entry,
                    dir_i,
                    _value(score, contact_id),
                    reducer_data.ht_values,
                    cap,
                )
        _update_slot(
            entry,
            wp.static(NUM_SPATIAL_DIRECTIONS),
            _value(-depth, contact_id),
            reducer_data.ht_values,
            cap,
        )
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

    # Voxel bin: deepest contact per shape-local voxel of shape_a.
    local = wp.transform_point(wp.transform_inverse(shape_transform[shape_a]), position)
    voxel = _voxel(local, aabb_lower, aabb_upper, voxel_res_arr[shape_a])
    voxel = wp.clamp(voxel, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1))
    group = voxel // wp.static(VALUES_PER_KEY)
    slot = voxel % wp.static(VALUES_PER_KEY)
    voxel_entry = _find_or_insert(
        _key(shape_a, shape_b, wp.static(NUM_NORMAL_BINS) + group),
        reducer_data.ht_keys,
        reducer_data.ht_active_slots,
    )
    if voxel_entry >= 0:
        _update_slot(
            voxel_entry, slot, _value(-depth, contact_id), reducer_data.ht_values, cap
        )
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)


@wp.func
def _reduce_centered_two_depths(
    shape_a: int,
    shape_b: int,
    position: wp.vec3,
    normal: wp.vec3,
    depth: float,
    fingerprint: int,
    centered_position: wp.vec3,
    inner_spatial_depth: float,
    outer_spatial_depth: float,
    X_ws_voxel_shape: wp.transform,
    aabb_lower_voxel: wp.vec3,
    aabb_upper_voxel: wp.vec3,
    voxel_res: wp.vec3i,
    reducer_data: GlobalContactReducerData,
) -> int:
    """Inner contacts outrank outer ones; pre-prune before buffering."""
    cap = reducer_data.ht_capacity
    use_inner = depth < inner_spatial_depth
    use_outer = depth < outer_spatial_depth
    if not use_outer:
        return -1

    bin_id = _normal_bin(normal)
    pos_2d = _project_to_bin(bin_id, centered_position)
    entry = _find_or_insert(
        _key(shape_a, shape_b, bin_id),
        reducer_data.ht_keys,
        reducer_data.ht_active_slots,
    )
    might_win = False
    if entry >= 0:
        if use_inner:
            probe = _value(-depth, 0)
            depth_slot = wp.static(NUM_SPATIAL_DIRECTIONS) * cap + entry
            if reducer_data.ht_values[depth_slot] < probe:
                might_win = True
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            if not might_win:
                score = wp.dot(pos_2d, _direction(dir_i))
                probe = _spatial_value(score, use_inner, 0) | wp.uint64(0xFFFFFFFF)
                if reducer_data.ht_values[dir_i * cap + entry] < probe:
                    might_win = True
    else:
        wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)

    local = wp.transform_point(X_ws_voxel_shape, position)
    voxel = _voxel(local, aabb_lower_voxel, aabb_upper_voxel, voxel_res)
    voxel = wp.clamp(voxel, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1))
    group = voxel // wp.static(VALUES_PER_KEY)
    slot = voxel % wp.static(VALUES_PER_KEY)
    voxel_key = _key(shape_a, shape_b, wp.static(NUM_NORMAL_BINS) + group)
    voxel_entry = -1
    if use_inner and not might_win:
        voxel_entry = _find_or_insert(
            voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        if voxel_entry >= 0:
            if reducer_data.ht_values[slot * cap + voxel_entry] < _value(-depth, 0):
                might_win = True
    if not might_win:
        return -1

    contact_id = _buffer_contact(
        shape_a, shape_b, position, normal, depth, fingerprint, reducer_data
    )
    if contact_id < 0:
        return -1
    if entry >= 0:
        for dir_i in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
            score = wp.dot(pos_2d, _direction(dir_i))
            _update_slot(
                entry,
                dir_i,
                _spatial_value(score, use_inner, contact_id),
                reducer_data.ht_values,
                cap,
            )
        if use_inner:
            _update_slot(
                entry,
                wp.static(NUM_SPATIAL_DIRECTIONS),
                _value(-depth, contact_id),
                reducer_data.ht_values,
                cap,
            )
    if use_inner:
        if voxel_entry < 0:
            voxel_entry = _find_or_insert(
                voxel_key, reducer_data.ht_keys, reducer_data.ht_active_slots
            )
        if voxel_entry >= 0:
            _update_slot(
                voxel_entry,
                slot,
                _value(-depth, contact_id),
                reducer_data.ht_values,
                cap,
            )
        else:
            wp.atomic_add(reducer_data.ht_insert_failures, 0, 1)
    return contact_id


@wp.kernel(enable_backward=False)
def _clear_active(
    ht_keys: wp.array[wp.uint64],
    ht_values: wp.array[wp.uint64],
    ht_active_slots: wp.array[wp.int32],
    contact_count: wp.array[wp.int32],
    ht_insert_failures: wp.array[wp.int32],
    ht_capacity: int,
    values_per_key: int,
    num_threads: int,
):
    tid = wp.tid()
    if tid == 0:
        contact_count[0] = 0
        ht_insert_failures[0] = 0
    # Every thread reads the active count; a second launch zeroes it.
    total_work = ht_active_slots[ht_capacity] * values_per_key
    i = tid
    while i < total_work:
        active_idx = i / values_per_key
        local_idx = i % values_per_key
        entry_idx = ht_active_slots[active_idx]
        if local_idx == 0:
            ht_keys[entry_idx] = HASHTABLE_EMPTY_KEY
        ht_values[local_idx * ht_capacity + entry_idx] = wp.uint64(0)
        i += num_threads


@wp.kernel(enable_backward=False)
def _zero_active_count(ht_active_slots: wp.array[wp.int32], ht_capacity: int):
    ht_active_slots[ht_capacity] = 0


@wp.kernel(enable_backward=False)
def _reduce_buffered_contacts(
    reducer_data: GlobalContactReducerData,
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
    total_num_threads: int,
):
    tid = wp.tid()
    num_contacts = reducer_data.contact_count[0]
    if num_contacts == 0:
        return
    num_contacts = wp.min(num_contacts, reducer_data.capacity)
    for i in range(tid, num_contacts, total_num_threads):
        _reduce_buffered(
            i,
            reducer_data,
            wp.static(BETA_THRESHOLD),
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        )


@wp.func
def _already_exported(contact_id: int, exported: _exported_ids, count: int) -> bool:
    j = int(0)
    while j < count:
        if exported[j] == contact_id:
            return True
        j = j + 1
    return False


@wp.kernel(enable_backward=False)
def _export_reduced_contacts(
    ht_keys: wp.array[wp.uint64],
    ht_values: wp.array[wp.uint64],
    ht_active_slots: wp.array[wp.int32],
    position_depth: wp.array[wp.vec4],
    normal: wp.array[wp.vec2],
    shape_pairs: wp.array[wp.vec2i],
    contact_fingerprints: wp.array[wp.int32],
    exported_flags: wp.array[wp.int32],
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_gap: wp.array[float],
    writer_data: ContactWriterData,
    total_num_threads: int,
):
    """One active entry per thread; each winning contact is written once."""
    tid = wp.tid()
    ht_capacity = ht_keys.shape[0]
    num_active = ht_active_slots[ht_capacity]
    if num_active == 0:
        return
    for i in range(tid, num_active, total_num_threads):
        entry_idx = ht_active_slots[i]
        exported = _exported_ids()
        num_exported = int(0)
        for slot in range(wp.static(VALUES_PER_KEY)):
            value = ht_values[slot * ht_capacity + entry_idx]
            if value == wp.uint64(0):
                continue
            contact_id = _contact_id(value)
            if _already_exported(contact_id, exported, num_exported):
                continue
            exported[num_exported] = contact_id
            num_exported = num_exported + 1
            # The same contact may also win a slot of another entry.
            if wp.atomic_add(exported_flags, contact_id, 1) > 0:
                continue
            pd = position_depth[contact_id]
            pair = shape_pairs[contact_id]
            shape_a = pair[0]
            shape_b = pair[1]
            contact = ContactData()
            contact.contact_point_center = wp.vec3(pd[0], pd[1], pd[2])
            contact.contact_normal_a_to_b = _decode_oct(normal[contact_id])
            contact.contact_distance = pd[3]
            contact.radius_eff_a = float(0.0)
            contact.radius_eff_b = float(0.0)
            if (
                shape_types[shape_a] == GeoType.SPHERE
                or shape_types[shape_a] == GeoType.CAPSULE
            ):
                contact.radius_eff_a = shape_data[shape_a][0]
            if (
                shape_types[shape_b] == GeoType.SPHERE
                or shape_types[shape_b] == GeoType.CAPSULE
            ):
                contact.radius_eff_b = shape_data[shape_b][0]
            contact.margin_a = shape_data[shape_a][3]
            contact.margin_b = shape_data[shape_b][3]
            contact.shape_a = shape_a
            contact.shape_b = shape_b
            contact.gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
            contact.sort_sub_key = contact_fingerprints[contact_id]
            write_contact(contact, writer_data, -1)


# --- Load balancing ----------------------------------------------------------


@wp.kernel(enable_backward=False)
def _mesh_plane_vert_counts(
    pairs: wp.array[wp.vec2i],
    pair_count_arr: wp.array[int],
    shape_source: wp.array[wp.uint64],
    vert_counts: wp.array[wp.int32],
):
    i = wp.tid()
    if i >= wp.min(pair_count_arr[0], pairs.shape[0]):
        vert_counts[i] = 0
        return
    mesh_id = shape_source[pairs[i][0]]
    count = int(0)
    if mesh_id != wp.uint64(0):
        count = wp.mesh_get(mesh_id).points.shape[0]
    vert_counts[i] = wp.int32(count)


@wp.kernel(enable_backward=False)
def _mesh_mesh_edge_counts(
    pairs: wp.array[wp.vec2i],
    pair_count_arr: wp.array[int],
    shape_edge_range: wp.array[wp.vec2i],
    edge_counts: wp.array[wp.int32],
):
    i = wp.tid()
    if i >= wp.min(pair_count_arr[0], pairs.shape[0]):
        edge_counts[i] = 0
        return
    pair = pairs[i]
    edges = shape_edge_range[pair[0]][1] + shape_edge_range[pair[1]][1]
    edge_counts[i] = wp.int32(edges)


@wp.kernel(enable_backward=False)
def _block_counts_from_weights(
    weight_prefix_sums: wp.array[wp.int32],
    weights: wp.array[wp.int32],
    pair_count_arr: wp.array[int],
    max_pairs: int,
    target_blocks: int,
    block_counts: wp.array[wp.int32],
):
    i = wp.tid()
    pair_count = wp.min(pair_count_arr[0], max_pairs)
    if i >= pair_count:
        block_counts[i] = 0
        return
    total_weight = weight_prefix_sums[pair_count - 1]
    weight_per_block = int(total_weight)
    if target_blocks > 0 and total_weight > 0:
        weight_per_block = wp.max(256, total_weight // target_blocks)
    w = int(weights[i])
    if weight_per_block > 0:
        blocks = wp.max(1, (w + weight_per_block - 1) // weight_per_block)
    else:
        blocks = 1
    block_counts[i] = wp.int32(blocks)


def _block_offsets(
    weights_kernel, inputs, pairs, count, targets, offsets, counts, sums
):
    """Per-pair weights -> inclusive scan -> block counts -> exclusive offsets."""
    n = counts.shape[0]
    kw = dict(device=counts.device, record_tape=False)
    wp.launch(weights_kernel, dim=n, inputs=[pairs, count, inputs, counts], **kw)
    wp.utils.array_scan(counts, sums, inclusive=True)
    wp.launch(
        _block_counts_from_weights,
        dim=n,
        inputs=[sums, counts, count, pairs.shape[0], targets, offsets],
        **kw,
    )
    wp.utils.array_scan(offsets, offsets, inclusive=False)


@wp.func
def _pair_of_block(combo_idx: int, offsets: wp.array[wp.int32], pair_count: int) -> int:
    lo = int(0)
    hi = int(pair_count)
    while lo < hi:
        mid = (lo + hi) // 2
        if offsets[mid + 1] <= combo_idx:
            lo = mid + 1
        else:
            hi = mid
    return lo


# --- Mesh-plane --------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _mesh_plane_contacts(
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    shape_gap: wp.array[float],
    pairs: wp.array[wp.vec2i],
    pair_count_arr: wp.array[int],
    block_offsets: wp.array[wp.int32],
    reducer_data: GlobalContactReducerData,
    total_num_blocks: int,
):
    """Every mesh vertex inside the margin+gap shell of an infinite plane."""
    block_id, t = wp.tid()
    pair_count = wp.min(pair_count_arr[0], pairs.shape[0])
    total_combos = block_offsets[pair_count]
    for combo_idx in range(block_id, total_combos, total_num_blocks):
        pair_idx = _pair_of_block(combo_idx, block_offsets, pair_count)
        block_in_pair = combo_idx - block_offsets[pair_idx]
        blocks_for_pair = block_offsets[pair_idx + 1] - block_offsets[pair_idx]
        mesh_shape = pairs[pair_idx][0]
        plane_shape = pairs[pair_idx][1]
        mesh_id = shape_source[mesh_shape]
        if mesh_id == wp.uint64(0):
            continue
        mesh = wp.mesh_get(mesh_id)
        num_vertices = mesh.points.shape[0]
        chunk_size = (num_vertices + blocks_for_pair - 1) // blocks_for_pair
        vert_start = block_in_pair * chunk_size
        vert_end = wp.min(vert_start + chunk_size, num_vertices)
        X_mesh_ws = shape_transform[mesh_shape]
        X_plane_ws = shape_transform[plane_shape]
        X_plane_sw = wp.transform_inverse(X_plane_ws)
        plane_normal = wp.transform_vector(X_plane_ws, wp.vec3(0.0, 0.0, 1.0))
        scale_data = shape_data[mesh_shape]
        mesh_scale = wp.vec3(scale_data[0], scale_data[1], scale_data[2])
        margin_mesh = shape_data[mesh_shape][3]
        margin_plane = shape_data[plane_shape][3]
        gap_sum = shape_gap[mesh_shape] + shape_gap[plane_shape]
        num_iterations = (vert_end - vert_start + wp.block_dim() - 1) // wp.block_dim()
        for i in range(num_iterations):
            vertex_idx = vert_start + i * wp.block_dim() + t
            if vertex_idx < vert_end:
                vertex = wp.transform_point(
                    X_mesh_ws, wp.cw_mul(mesh.points[vertex_idx], mesh_scale)
                )
                in_plane = wp.transform_point(X_plane_sw, vertex)
                on_plane = wp.transform_point(
                    X_plane_ws, wp.vec3(in_plane[0], in_plane[1], 0.0)
                )
                distance = wp.dot(vertex - on_plane, plane_normal)
                if distance < gap_sum + margin_mesh + margin_plane:
                    _buffer_contact(
                        mesh_shape,
                        plane_shape,
                        (vertex + on_plane) * 0.5,
                        -plane_normal,
                        distance,
                        vertex_idx,
                        reducer_data,
                    )


# --- Mesh-convex midphase and per-triangle contacts ---------------------------


@wp.func
def _safe_inverse(s: float, eps: float) -> float:
    return 1.0 / wp.where(wp.abs(s) > eps, s, wp.where(s >= 0.0, eps, -eps))


@wp.kernel(enable_backward=False)
def _mesh_triangle_overlaps(
    shape_types: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    shape_gap: wp.array[float],
    shape_data: wp.array[wp.vec4],
    shape_pairs_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_count: wp.array[int],
    total_num_threads: int,
    triangle_pairs: wp.array[wp.vec3i],
    triangle_pairs_count: wp.array[int],
):
    """BVH triangles within the margin+gap shell of the convex shape's AABB."""
    tid, j = wp.tid()
    for i in range(tid, shape_pairs_mesh_count[0], total_num_threads):
        pair = shape_pairs_mesh[i]
        type_a = shape_types[pair[0]]
        type_b = shape_types[pair[1]]
        mesh_shape = -1
        other = -1
        if type_a == GeoType.MESH and type_b != GeoType.MESH:
            mesh_shape = pair[0]
            other = pair[1]
        elif type_b == GeoType.MESH and type_a != GeoType.MESH:
            mesh_shape = pair[1]
            other = pair[0]
        else:
            continue
        mesh_id = shape_source[mesh_shape]
        if mesh_id == wp.uint64(0):
            continue
        threshold = (
            shape_gap[other]
            + shape_gap[mesh_shape]
            + shape_data[other][3]
            + shape_data[mesh_shape][3]
        )
        X_mesh_shape = wp.transform_multiply(
            wp.transform_inverse(shape_transform[mesh_shape]), shape_transform[other]
        )
        data = shape_data[other]
        convex = GenericShapeData()
        convex.shape_type = shape_types[other]
        convex.scale = wp.vec3(data[0], data[1], data[2])
        convex.auxiliary = wp.vec3(0.0, 0.0, 0.0)
        if convex.shape_type == GeoType.CONVEX_MESH:
            convex.auxiliary = pack_mesh_ptr(shape_source[other])
        lower, upper = compute_tight_aabb_from_support(
            convex,
            wp.transform_get_rotation(X_mesh_shape),
            wp.transform_get_translation(X_mesh_shape),
            SupportMapDataProvider(),
        )
        # The BVH holds unscaled points: divide box and threshold per axis.
        s = shape_data[mesh_shape]
        inv = wp.vec3(
            _safe_inverse(s[0], 1.0e-12),
            _safe_inverse(s[1], 1.0e-12),
            _safe_inverse(s[2], 1.0e-12),
        )
        a = wp.cw_mul(lower, inv)
        b = wp.cw_mul(upper, inv)
        margin = wp.vec3(
            threshold / wp.max(wp.abs(s[0]), 1.0e-12),
            threshold / wp.max(wp.abs(s[1]), 1.0e-12),
            threshold / wp.max(wp.abs(s[2]), 1.0e-12),
        )
        lower = wp.vec3(wp.min(a[0], b[0]), wp.min(a[1], b[1]), wp.min(a[2], b[2]))
        upper = wp.vec3(wp.max(a[0], b[0]), wp.max(a[1], b[1]), wp.max(a[2], b[2]))
        query = wp.tile_mesh_query_aabb(mesh_id, lower - margin, upper + margin)
        while wp.tile_query_valid(query):
            tri_index = wp.untile(wp.tile_mesh_query_aabb_next(query))
            has_tri = 0
            if tri_index >= 0:
                has_tri = 1
            scan = wp.tile_scan_inclusive(wp.tile(has_tri))
            offset = 0
            if j == wp.block_dim() - 1:
                offset = wp.atomic_add(
                    triangle_pairs_count, 0, scan[wp.block_dim() - 1]
                )
            base = wp.tile(offset)[wp.block_dim() - 1]
            if tri_index >= 0:
                out = base + scan[j] - has_tri
                if out < triangle_pairs.shape[0]:
                    triangle_pairs[out] = wp.vec3i(mesh_shape, other, tri_index)


@wp.func
def _triangle_shape(
    mesh_id: wp.uint64, scale: wp.vec3, X_mesh_ws: wp.transform, tri: int
):
    mesh = wp.mesh_get(mesh_id)
    idx0 = mesh.indices[tri * 3 + 0]
    idx1 = mesh.indices[tri * 3 + 1]
    idx2 = mesh.indices[tri * 3 + 2]
    # Mirrored scale flips winding; keep triangles outward facing.
    if scale[0] * scale[1] * scale[2] < 0.0:
        tmp = idx1
        idx1 = idx2
        idx2 = tmp
    v0 = wp.transform_point(X_mesh_ws, wp.cw_mul(mesh.points[idx0], scale))
    v1 = wp.transform_point(X_mesh_ws, wp.cw_mul(mesh.points[idx1], scale))
    v2 = wp.transform_point(X_mesh_ws, wp.cw_mul(mesh.points[idx2], scale))
    shape = GenericShapeData()
    shape.shape_type = int(GeoTypeEx.TRIANGLE)
    shape.scale = v1 - v0
    shape.auxiliary = v2 - v0
    return shape, v0


_triangle_gjk_mpr = create_compute_gjk_mpr_contacts(write_contact_to_reducer)


@wp.kernel(enable_backward=False)
def _mesh_triangle_contacts(
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    shape_gap: wp.array[float],
    triangle_pairs: wp.array[wp.vec3i],
    triangle_pairs_count: wp.array[int],
    reducer_data: GlobalContactReducerData,
    total_num_threads: int,
):
    tid = wp.tid()
    for i in range(tid, triangle_pairs_count[0], total_num_threads):
        if i >= triangle_pairs.shape[0]:
            break
        triple = triangle_pairs[i]
        shape_a = triple[0]
        shape_b = triple[1]
        s = shape_data[shape_a]
        tri, pos_a = _triangle_shape(
            shape_source[shape_a],
            wp.vec3(s[0], s[1], s[2]),
            shape_transform[shape_a],
            triple[2],
        )
        pos_b, quat_b, convex, _scale_b, margin_b = extract_shape_data(
            shape_b, shape_transform, shape_types, shape_data, shape_source
        )
        # Back-face culling against the convex center.
        if wp.dot(wp.cross(tri.scale, tri.auxiliary), pos_b - pos_a) < 0.0:
            continue
        _triangle_gjk_mpr(
            tri,
            convex,
            wp.quat_identity(),
            quat_b,
            pos_a,
            pos_b,
            shape_gap[shape_a] + shape_gap[shape_b],
            shape_a,
            shape_b,
            s[3],
            margin_b,
            reducer_data,
            (triple[2] << 1) | 1,
        )


# --- Mesh-mesh SDF contacts --------------------------------------------------


@wp.struct
class _EdgeCull:
    edge_idx: int
    midpoint_sdf: float


@wp.struct
class _Cell:
    ix: int
    iy: int
    iz: int
    tx: float
    ty: float
    tz: float
    x_base: int
    y_base: int
    z_base: int
    start_slot: wp.uint32


@wp.func
def _locate_cell(sdf: TextureSDFData, f: wp.vec3) -> _Cell:
    coarse_x = sdf.coarse_texture.width - 1
    coarse_y = sdf.coarse_texture.height - 1
    coarse_z = sdf.coarse_texture.depth - 1
    fine_x = float(coarse_x) * sdf.subgrid_size_f
    fine_y = float(coarse_y) * sdf.subgrid_size_f
    fine_z = float(coarse_z) * sdf.subgrid_size_f
    fx = wp.clamp(f[0], 0.0, fine_x)
    fy = wp.clamp(f[1], 0.0, fine_y)
    fz = wp.clamp(f[2], 0.0, fine_z)
    ix = wp.clamp(int(wp.floor(fx)), 0, int(fine_x) - 1)
    iy = wp.clamp(int(wp.floor(fy)), 0, int(fine_y) - 1)
    iz = wp.clamp(int(wp.floor(fz)), 0, int(fine_z) - 1)
    cell = _Cell()
    cell.ix = ix
    cell.iy = iy
    cell.iz = iz
    cell.tx = fx - float(ix)
    cell.ty = fy - float(iy)
    cell.tz = fz - float(iz)
    cell.x_base = wp.clamp(int(float(ix) * sdf.fine_to_coarse), 0, coarse_x - 1)
    cell.y_base = wp.clamp(int(float(iy) * sdf.fine_to_coarse), 0, coarse_y - 1)
    cell.z_base = wp.clamp(int(float(iz) * sdf.fine_to_coarse), 0, coarse_z - 1)
    cell.start_slot = sdf.subgrid_start_slots[cell.x_base, cell.y_base, cell.z_base]
    return cell


@wp.func
def _texture_sdf(sdf: TextureSDFData, local_pos: wp.vec3) -> float:
    """Hardware-filtered sparse SDF value, extrapolated outside its box."""
    clamped = wp.vec3(
        wp.clamp(local_pos[0], sdf.sdf_box_lower[0], sdf.sdf_box_upper[0]),
        wp.clamp(local_pos[1], sdf.sdf_box_lower[1], sdf.sdf_box_upper[1]),
        wp.clamp(local_pos[2], sdf.sdf_box_lower[2], sdf.sdf_box_upper[2]),
    )
    diff_mag = wp.length(local_pos - clamped)
    cell = _locate_cell(sdf, wp.cw_mul(clamped - sdf.sdf_box_lower, sdf.inv_sdf_dx))
    value = float(0.0)
    if cell.start_slot >= wp.static(SLOT_LINEAR):
        cx = float(cell.x_base)
        cy = float(cell.y_base)
        cz = float(cell.z_base)
        coarse = (
            wp.vec3(
                float(cell.ix) + cell.tx,
                float(cell.iy) + cell.ty,
                float(cell.iz) + cell.tz,
            )
            * sdf.fine_to_coarse
        )
        value = wp.texture_sample(
            sdf.coarse_texture,
            wp.vec3f(
                cx + (coarse[0] - cx) + 0.5,
                cy + (coarse[1] - cy) + 0.5,
                cz + (coarse[2] - cz) + 0.5,
            ),
            dtype=float,
        )
    else:
        block_x = float(cell.start_slot & wp.uint32(0x3FF))
        block_y = float((cell.start_slot >> wp.uint32(10)) & wp.uint32(0x3FF))
        block_z = float((cell.start_slot >> wp.uint32(20)) & wp.uint32(0x3FF))
        lx = float(cell.ix) - float(cell.x_base) * sdf.subgrid_size_f
        ly = float(cell.iy) - float(cell.y_base) * sdf.subgrid_size_f
        lz = float(cell.iz) - float(cell.z_base) * sdf.subgrid_size_f
        ox = block_x * sdf.subgrid_samples_f + lx + 0.5
        oy = block_y * sdf.subgrid_samples_f + ly + 0.5
        oz = block_z * sdf.subgrid_samples_f + lz + 0.5
        raw = wp.texture_sample(
            sdf.subgrid_texture,
            wp.vec3f(ox + cell.tx, oy + cell.ty, oz + cell.tz),
            dtype=float,
        )
        value = raw * sdf.subgrids_sdf_value_range + sdf.subgrids_min_sdf_value
    return value + diff_mag


@wp.func
def _texture_sdf_grad(sdf: TextureSDFData, local_pos: wp.vec3) -> wp.vec3:
    """Centred hardware differences; the clamp direction outside the box."""
    clamped = wp.vec3(
        wp.clamp(local_pos[0], sdf.sdf_box_lower[0], sdf.sdf_box_upper[0]),
        wp.clamp(local_pos[1], sdf.sdf_box_lower[1], sdf.sdf_box_upper[1]),
        wp.clamp(local_pos[2], sdf.sdf_box_lower[2], sdf.sdf_box_upper[2]),
    )
    diff = local_pos - clamped
    diff_mag = wp.length(diff)
    if diff_mag > 0.0:
        return diff / diff_mag
    h_x = 0.5 / sdf.inv_sdf_dx[0]
    h_y = 0.5 / sdf.inv_sdf_dx[1]
    h_z = 0.5 / sdf.inv_sdf_dx[2]
    gx = (
        _texture_sdf(sdf, local_pos + wp.vec3(h_x, 0.0, 0.0))
        - _texture_sdf(sdf, local_pos - wp.vec3(h_x, 0.0, 0.0))
    ) / (2.0 * h_x)
    gy = (
        _texture_sdf(sdf, local_pos + wp.vec3(0.0, h_y, 0.0))
        - _texture_sdf(sdf, local_pos - wp.vec3(0.0, h_y, 0.0))
    ) / (2.0 * h_y)
    gz = (
        _texture_sdf(sdf, local_pos + wp.vec3(0.0, 0.0, h_z))
        - _texture_sdf(sdf, local_pos - wp.vec3(0.0, 0.0, h_z))
    ) / (2.0 * h_z)
    return wp.vec3(gx, gy, gz)


@wp.func
def _mesh_sdf(mesh_id: wp.uint64, pos: wp.vec3, max_dist: float) -> float:
    res = wp.mesh_query_point_sign_parity(mesh_id, pos, max_dist)
    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        return wp.length(pos - closest) * res.sign
    return max_dist


@wp.func
def _mesh_sdf_grad(
    mesh_id: wp.uint64, pos: wp.vec3, max_dist: float
) -> tuple[float, wp.vec3]:
    res = wp.mesh_query_point_sign_parity(mesh_id, pos, max_dist)
    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        diff = pos - closest
        dist = wp.length(diff)
        gradient = wp.vec3(0.0, 0.0, 0.0)
        if dist > 0.0:
            gradient = (diff / dist) * res.sign
        else:
            mesh = wp.mesh_get(mesh_id)
            v0 = mesh.points[mesh.indices[res.face * 3 + 0]]
            v1 = mesh.points[mesh.indices[res.face * 3 + 1]]
            v2 = mesh.points[mesh.indices[res.face * 3 + 2]]
            gradient = wp.normalize(wp.cross(v1 - v0, v2 - v0)) * res.sign
        return dist * res.sign, gradient
    return max_dist, wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _sdf_at(
    sdf: TextureSDFData, mesh_id: wp.uint64, use_bvh: bool, p: wp.vec3
) -> float:
    if use_bvh:
        return _mesh_sdf(mesh_id, p, 1000.0)
    return _texture_sdf(sdf, p)


@wp.func
def _deepest_on_edge(
    sdf: TextureSDFData,
    mesh_id: wp.uint64,
    v0: wp.vec3,
    v1: wp.vec3,
    midpoint_sdf: float,
    use_bvh: bool,
    precision: float,
):
    """Brent minimisation of the SDF along v0 + t (v1 - v0), at most 5 steps."""
    golden = 0.3819660112501051
    edge = v1 - v0
    tol_floor = 0.5 * precision / (wp.length(edge) + 1.0e-12)
    a = float(0.0)
    b = float(1.0)
    x = float(0.5)
    w = float(0.5)
    v = float(0.5)
    fx = midpoint_sdf
    fw = fx
    fv = fx
    d_step = float(0.0)
    e_step = float(0.0)
    for _iter in range(5):
        m = 0.5 * (a + b)
        tol = wp.max(1.0e-2 * wp.abs(x) + 1.0e-8, tol_floor)
        tol2 = 2.0 * tol
        if wp.abs(x - m) <= tol2 - 0.5 * (b - a):
            break
        use_parabolic = False
        p_num = float(0.0)
        q_denom = float(0.0)
        if wp.abs(e_step) > tol:
            r = (x - w) * (fx - fv)
            q_denom = (x - v) * (fx - fw)
            p_num = (x - v) * q_denom - (x - w) * r
            q_denom = 2.0 * (q_denom - r)
            if q_denom > 0.0:
                p_num = -p_num
            else:
                q_denom = -q_denom
            if wp.abs(p_num) < 0.5 * wp.abs(q_denom * e_step):
                u_trial = x + p_num / q_denom
                if u_trial - a >= tol2 and b - u_trial >= tol2:
                    use_parabolic = True
        if use_parabolic:
            e_step = d_step
            d_step = p_num / q_denom
        else:
            if x >= m:
                e_step = a - x
            else:
                e_step = b - x
            d_step = golden * e_step
        if wp.abs(d_step) >= tol:
            u = x + d_step
        else:
            if d_step > 0.0:
                u = x + tol
            else:
                u = x - tol
        fu = _sdf_at(sdf, mesh_id, use_bvh, v0 + edge * u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v = w
            fv = fw
            w = x
            fw = fx
            x = u
            fx = fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                fv = fw
                w = u
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    # Endpoints only while the bracket still contains them.
    best_t = x
    best_f = fx
    if a == 0.0:
        f_end = _sdf_at(sdf, mesh_id, use_bvh, v0)
        if f_end < best_f:
            best_t = 0.0
            best_f = f_end
    if b == 1.0:
        f_end = _sdf_at(sdf, mesh_id, use_bvh, v0 + edge)
        if f_end < best_f:
            best_t = 1.0
            best_f = f_end
    return best_f, v0 + edge * best_t


@wp.func
def _edge(
    mesh_id: wp.uint64,
    edges: wp.array[wp.vec2i],
    edge_range: wp.vec2i,
    scale: wp.vec3,
    X: wp.transform,
    edge_idx: int,
):
    mesh = wp.mesh_get(mesh_id)
    e = edges[edge_range[0] + edge_idx]
    v0 = wp.transform_point(X, wp.cw_mul(mesh.points[e[0]], scale))
    v1 = wp.transform_point(X, wp.cw_mul(mesh.points[e[1]], scale))
    return v0, v1


@wp.kernel(enable_backward=False)
def _mesh_mesh_contacts(
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    texture_sdf_table: wp.array[TextureSDFData],
    shape_sdf_index: wp.array[wp.int32],
    shape_gap: wp.array[float],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
    pairs: wp.array[wp.vec2i],
    pair_count_arr: wp.array[int],
    mesh_edge_indices: wp.array[wp.vec2i],
    shape_edge_range: wp.array[wp.vec2i],
    block_offsets: wp.array[wp.int32],
    reducer_data: GlobalContactReducerData,
    total_num_blocks: int,
):
    """Edges of each mesh against the other mesh's SDF, both directions."""
    block_id, t = wp.tid()
    pair_count = wp.min(pair_count_arr[0], pairs.shape[0])
    total_combos = block_offsets[pair_count]
    edge_stack = wp.tile_stack(capacity=STACK_CAPACITY, dtype=_EdgeCull)
    # Next edge the cooperative cull starts from (a high-water mark).
    progress = wp.tile_zeros(shape=1, dtype=int, storage="shared")
    for combo_idx in range(block_id, total_combos, total_num_blocks):
        pair_idx = _pair_of_block(combo_idx, block_offsets, pair_count)
        pair_block_start = block_offsets[pair_idx]
        block_in_pair = combo_idx - pair_block_start
        blocks_for_pair = block_offsets[pair_idx + 1] - pair_block_start
        pair = pairs[pair_idx]
        gap_sum = shape_gap[pair[0]] + shape_gap[pair[1]]
        for mode in range(2):
            tri_shape = pair[mode]
            sdf_shape = pair[1 - mode]
            mesh_id_tri = shape_source[tri_shape]
            mesh_id_sdf = shape_source[sdf_shape]
            if mesh_id_tri == wp.uint64(0):
                continue
            sdf_idx = shape_sdf_index[sdf_shape]
            use_bvh = sdf_idx < 0 or sdf_idx >= texture_sdf_table.shape[0]
            if not use_bvh:
                use_bvh = texture_sdf_table[sdf_idx].coarse_texture.width == 0
            if use_bvh and mesh_id_sdf == wp.uint64(0):
                continue
            data_tri = shape_data[tri_shape]
            data_sdf = shape_data[sdf_shape]
            scale_tri = wp.vec3(data_tri[0], data_tri[1], data_tri[2])
            X_tri_ws = shape_transform[tri_shape]
            X_sdf_ws = shape_transform[sdf_shape]
            X_ws_tri = wp.transform_inverse(X_tri_ws)
            aabb_lower_tri = shape_collision_aabb_lower[tri_shape]
            aabb_upper_tri = shape_collision_aabb_upper[tri_shape]
            voxel_res_tri = shape_voxel_resolution[tri_shape]
            texture_sdf = TextureSDFData()
            sdf_scale = wp.vec3(data_sdf[0], data_sdf[1], data_sdf[2])
            if not use_bvh:
                texture_sdf = texture_sdf_table[sdf_idx]
                if texture_sdf.scale_baked:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
            X_mesh_to_sdf = wp.transform_multiply(
                wp.transform_inverse(X_sdf_ws), X_tri_ws
            )
            margin_tri = data_tri[3]
            margin_sdf = data_sdf[3]
            midpoint = (
                wp.transform_get_translation(X_tri_ws)
                + wp.transform_get_translation(X_sdf_ws)
            ) * 0.5
            # Sign-preserving safe inverse; min magnitude scales distances.
            sx = wp.where(
                wp.abs(sdf_scale[0]) > 1.0e-10,
                sdf_scale[0],
                wp.where(sdf_scale[0] >= 0.0, 1.0e-10, -1.0e-10),
            )
            sy = wp.where(
                wp.abs(sdf_scale[1]) > 1.0e-10,
                sdf_scale[1],
                wp.where(sdf_scale[1] >= 0.0, 1.0e-10, -1.0e-10),
            )
            sz = wp.where(
                wp.abs(sdf_scale[2]) > 1.0e-10,
                sdf_scale[2],
                wp.where(sdf_scale[2] >= 0.0, 1.0e-10, -1.0e-10),
            )
            inv_sdf_scale = wp.vec3(1.0 / sx, 1.0 / sy, 1.0 / sz)
            min_sdf_scale = wp.min(wp.min(wp.abs(sx), wp.abs(sy)), wp.abs(sz))
            contact_threshold = gap_sum + margin_tri + margin_sdf
            threshold_unscaled = contact_threshold / min_sdf_scale
            voxel_radius = float(0.0)
            # Gap never loosens the edge-search precision.
            precision = (margin_tri + margin_sdf) / min_sdf_scale
            if not use_bvh:
                voxel_radius = texture_sdf.voxel_radius
                precision = wp.min(precision, voxel_radius)
            edge_range_tri = shape_edge_range[tri_shape]
            num_edges = edge_range_tri[1]
            chunk_size = (num_edges + blocks_for_pair - 1) // blocks_for_pair
            edge_start = block_in_pair * chunk_size
            edge_end = wp.min(edge_start + chunk_size, num_edges)
            wp.tile_scatter_masked(progress, 0, edge_start, t == 0)
            sdf_lower = texture_sdf.sdf_box_lower
            sdf_upper = texture_sdf.sdf_box_upper
            # Fill the stack with culled edges, then drain it completely: a
            # pop removes at most block_dim items and the last push can
            # overshoot capacity by up to block_dim.
            while wp.tile_extract(progress, 0) < edge_end:
                capacity = wp.block_dim()
                while (
                    wp.tile_extract(progress, 0) < edge_end
                    and wp.tile_stack_count(edge_stack) < capacity
                ):
                    edge_idx = wp.tile_extract(progress, 0) + t
                    add_edge = False
                    midpoint_sdf = float(0.0)
                    if edge_idx < edge_end:
                        v0s, v1s = _edge(
                            mesh_id_tri,
                            mesh_edge_indices,
                            edge_range_tri,
                            scale_tri,
                            X_mesh_to_sdf,
                            edge_idx,
                        )
                        v0c = wp.cw_mul(v0s, inv_sdf_scale)
                        v1c = wp.cw_mul(v1s, inv_sdf_scale)
                        center = (v0c + v1c) * 0.5
                        cull = wp.length(v1c - v0c) * 0.5 + threshold_unscaled
                        if use_bvh:
                            midpoint_sdf = _mesh_sdf(mesh_id_sdf, center, 1.01 * cull)
                            add_edge = midpoint_sdf <= cull
                        else:
                            clamped = wp.min(wp.max(center, sdf_lower), sdf_upper)
                            if wp.length_sq(center - clamped) > cull * cull:
                                add_edge = False
                            else:
                                midpoint_sdf = _texture_sdf(texture_sdf, center)
                                add_edge = midpoint_sdf <= cull
                    item = _EdgeCull()
                    item.edge_idx = edge_idx
                    item.midpoint_sdf = midpoint_sdf
                    wp.tile_stack_push(edge_stack, item, add_edge)
                    old_progress = wp.tile_extract(progress, 0)
                    wp.tile_scatter_masked(progress, 0, old_progress + capacity, t == 0)
                while wp.tile_stack_count(edge_stack) > 0:
                    popped, edge_slot = wp.tile_stack_pop(edge_stack)
                    my_edge = popped.edge_idx
                    cached_sdf = popped.midpoint_sdf
                    if edge_slot >= 0:
                        v0s, v1s = _edge(
                            mesh_id_tri,
                            mesh_edge_indices,
                            edge_range_tri,
                            scale_tri,
                            X_mesh_to_sdf,
                            my_edge,
                        )
                        v0 = wp.cw_mul(v0s, inv_sdf_scale)
                        v1 = wp.cw_mul(v1s, inv_sdf_scale)
                        dist_unscaled, point_unscaled = _deepest_on_edge(
                            texture_sdf,
                            mesh_id_sdf,
                            v0,
                            v1,
                            cached_sdf,
                            use_bvh,
                            precision,
                        )
                        # A gap-widened cull may find minima the inner shell
                        # would not consider; an alleged inner contact must
                        # still pass the 1-Lipschitz inner cull.
                        dist_approx = dist_unscaled * min_sdf_scale
                        inner = margin_tri + margin_sdf
                        consistent = True
                        if dist_approx < inner:
                            radius = wp.length(v1 - v0) * 0.5 + inner / min_sdf_scale
                            center = (v0 + v1) * 0.5
                            if not use_bvh:
                                clamped = wp.min(wp.max(center, sdf_lower), sdf_upper)
                                if wp.length_sq(center - clamped) > radius * radius:
                                    consistent = False
                            if consistent:
                                consistent = cached_sdf <= radius
                        if dist_approx < contact_threshold and consistent:
                            direction_unscaled = wp.vec3(0.0, 0.0, 0.0)
                            if use_bvh:
                                dist_unscaled, direction_unscaled = _mesh_sdf_grad(
                                    mesh_id_sdf, point_unscaled, 1000.0
                                )
                            else:
                                # Brent's value at the point is reused.
                                direction_unscaled = _texture_sdf_grad(
                                    texture_sdf, point_unscaled
                                )
                            dist = dist_unscaled * min_sdf_scale
                            direction = wp.cw_mul(direction_unscaled, inv_sdf_scale)
                            grad_len = wp.length(direction)
                            if grad_len > 0.0:
                                direction = direction / grad_len
                            else:
                                direction = direction_unscaled
                            point_world = wp.transform_point(
                                X_sdf_ws, wp.cw_mul(point_unscaled, sdf_scale)
                            )
                            direction_world = wp.transform_vector(X_sdf_ws, direction)
                            direction_len = wp.length(direction_world)
                            if direction_len > 0.0:
                                direction_world = direction_world / direction_len
                            else:
                                fallback = point_world - wp.transform_get_translation(
                                    X_sdf_ws
                                )
                                fallback_len = wp.length(fallback)
                                if fallback_len > 0.0:
                                    direction_world = fallback / fallback_len
                                else:
                                    direction_world = wp.vec3(0.0, 1.0, 0.0)
                            normal = direction_world
                            if mode == 0:
                                normal = -direction_world
                            inner_depth = inner
                            if not use_bvh:
                                inner_depth += wp.min(
                                    voxel_radius * min_sdf_scale, gap_sum
                                )
                            _reduce_centered_two_depths(
                                pair[0],
                                pair[1],
                                point_world,
                                normal,
                                dist,
                                (my_edge << 2) | (mode << 1),
                                point_world - midpoint,
                                inner_depth,
                                inner + gap_sum,
                                X_ws_tri,
                                aabb_lower_tri,
                                aabb_upper_tri,
                                voxel_res_tri,
                                reducer_data,
                            )
                wp.tile_stack_clear(edge_stack)


# --- Narrow-phase orchestration ----------------------------------------------


def launch_mesh_stage(
    narrow,
    reducer_data,
    block_dim,
    num_threads,
    shape_types,
    shape_data,
    shape_transform,
    shape_source,
    shape_sdf_index,
    shape_gap,
    shape_collision_aabb_lower,
    shape_collision_aabb_upper,
    shape_voxel_resolution,
    texture_sdf_data,
    mesh_edge_indices,
    shape_edge_range,
    writer_data,
    device,
):
    """Mesh-plane, mesh-triangle and mesh-mesh contacts through the reducer.

    ``narrow`` owns the routed pair lists and reducer
    (``collision_buffers.NarrowBuffers``); ``reducer_data`` is its
    reducer's struct, built once by the caller.
    ``block_dim``/``num_threads`` are the caller's GJK/export launch geometry.
    """
    kw = dict(device=device, record_tape=False)
    wp.launch(
        _mesh_triangle_overlaps,
        dim=[narrow.num_tile_blocks, narrow.tile_size_mesh_convex],
        inputs=[
            shape_types,
            shape_transform,
            shape_source,
            shape_gap,
            shape_data,
            narrow.shape_pairs_mesh,
            narrow.shape_pairs_mesh_count,
            narrow.num_tile_blocks,
        ],
        outputs=[narrow.triangle_pairs, narrow.triangle_pairs_count],
        block_dim=narrow.tile_size_mesh_convex,
        **kw,
    )
    reducer = narrow.global_contact_reducer
    table = reducer.hashtable
    threads = min(1024, table.capacity)
    wp.launch(
        _clear_active,
        dim=threads,
        inputs=[
            table.keys,
            reducer.ht_values,
            table.active_slots,
            reducer.contact_count,
            reducer.ht_insert_failures,
            table.capacity,
            reducer.values_per_key,
            threads,
        ],
        **kw,
    )
    wp.launch(
        _zero_active_count, dim=1, inputs=[table.active_slots, table.capacity], **kw
    )
    _block_offsets(
        _mesh_plane_vert_counts,
        shape_source,
        narrow.shape_pairs_mesh_plane,
        narrow.shape_pairs_mesh_plane_count,
        narrow.mesh_plane_target_blocks,
        narrow.mesh_plane_block_offsets,
        narrow.mesh_plane_block_counts,
        narrow.mesh_plane_weight_prefix_sums,
    )
    wp.launch_tiled(
        _mesh_plane_contacts,
        dim=(narrow.num_mesh_plane_blocks,),
        inputs=[
            shape_data,
            shape_transform,
            shape_source,
            shape_gap,
            narrow.shape_pairs_mesh_plane,
            narrow.shape_pairs_mesh_plane_count,
            narrow.mesh_plane_block_offsets,
            reducer_data,
            narrow.num_mesh_plane_blocks,
        ],
        block_dim=narrow.tile_size_mesh_plane,
        **kw,
    )
    wp.launch(
        _mesh_triangle_contacts,
        dim=num_threads,
        inputs=[
            shape_types,
            shape_data,
            shape_transform,
            shape_source,
            shape_gap,
            narrow.triangle_pairs,
            narrow.triangle_pairs_count,
            reducer_data,
            num_threads,
        ],
        block_dim=block_dim,
        **kw,
    )
    # Buffered mesh-plane/triangle contacts enter the table before mesh-mesh.
    wp.launch(
        _reduce_buffered_contacts,
        dim=num_threads,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
            num_threads,
        ],
        block_dim=block_dim,
        **kw,
    )
    _block_offsets(
        _mesh_mesh_edge_counts,
        shape_edge_range,
        narrow.shape_pairs_mesh_mesh,
        narrow.shape_pairs_mesh_mesh_count,
        narrow.mesh_mesh_target_blocks,
        narrow.mesh_mesh_block_offsets,
        narrow.mesh_mesh_block_counts,
        narrow.mesh_mesh_weight_prefix_sums,
    )
    wp.launch_tiled(
        _mesh_mesh_contacts,
        dim=(narrow.num_mesh_mesh_blocks,),
        inputs=[
            shape_data,
            shape_transform,
            shape_source,
            texture_sdf_data,
            shape_sdf_index,
            shape_gap,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
            narrow.shape_pairs_mesh_mesh,
            narrow.shape_pairs_mesh_mesh_count,
            mesh_edge_indices,
            shape_edge_range,
            narrow.mesh_mesh_block_offsets,
            reducer_data,
            narrow.num_mesh_mesh_blocks,
        ],
        block_dim=narrow.tile_size_mesh_mesh,
        **kw,
    )
    reducer.exported_flags.zero_()
    wp.launch(
        _export_reduced_contacts,
        dim=num_threads,
        inputs=[
            table.keys,
            reducer.ht_values,
            table.active_slots,
            reducer.position_depth,
            reducer.normal,
            reducer.shape_pairs,
            reducer.contact_fingerprints,
            reducer.exported_flags,
            shape_types,
            shape_data,
            shape_gap,
            writer_data,
            num_threads,
        ],
        block_dim=block_dim,
        **kw,
    )
