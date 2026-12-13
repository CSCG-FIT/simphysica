# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Capacities, pair tables and buffers of the local collision driver.

Local Warp implementation of the collision stage.
``_estimate_rigid_contact_max``, ``_compute_per_world_shape_pairs_max``),
geometry/broad_phase_common.py (``precompute_world_map``),
broad_phase_sap.py (``BroadPhaseSAP.__init__``), narrow_phase.py
(``NarrowPhase.__init__``), contact_reduction_global.py
(``GlobalContactReducer``) and hashtable.py (``HashTable``), for the
configuration :mod:`collision_pipeline` supports: segmented SAP, reduction on,
non-deterministic packing, no hydroelastic pairs, no heightfields.

Everything here runs once on the host at construction: numpy over model
arrays and ``wp.zeros``/``wp.full`` allocations, no kernels. Capacities,
counter layout, launch geometry and pair ordering equal Newton's, so the
local kernels see the buffers Newton's constructor would have built.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton import GeoType, ShapeFlags

from .collision_contact_data import GlobalContactReducerData
from .collision_mesh import MESH_SDF_BLOCK_DIM, VALUES_PER_KEY

HASHTABLE_EMPTY_KEY = 0xFFFFFFFFFFFFFFFF


def collide_mask(model) -> np.ndarray:
    """Shapes taking part in shape/shape collision."""
    flags = getattr(model, "shape_flags", None)
    if flags is None:
        return np.ones(model.shape_count, dtype=bool)
    return (flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0


def estimate_rigid_contact_max(model) -> int:
    """Newton's neighbour-budget estimate when no capacity is given."""
    if getattr(model, "shape_type", None) is None:
        return 1000
    types = model.shape_type.numpy()
    colliding = collide_mask(model)
    primitive_cpp, mesh_cpp, neighbors = 5, 40, 20
    mesh = colliding & ((types == int(GeoType.MESH)) | (types == int(GeoType.HFIELD)))
    plane = colliding & (types == int(GeoType.PLANE))
    non_plane = colliding & ~plane
    meshes, non_planes = int(mesh.sum()), int(non_plane.sum())
    primitives, planes = non_planes - meshes, int(plane.sum())
    total = (
        primitives * neighbors * primitive_cpp + meshes * neighbors * mesh_cpp
    ) // 2
    avg_cpp = (
        (primitives * primitive_cpp + meshes * mesh_cpp) // max(non_planes, 1)
        if non_planes > 0
        else 0
    )
    if planes > 0 and non_planes > 0:
        world = model.shape_world
        worlds = getattr(model, "world_count", 0)
        sw = world.numpy() if world is not None and worlds > 0 else None
        if sw is not None and len(sw) == len(types):
            glob = sw == -1
            g_planes = int(np.count_nonzero(glob & plane))
            g_non = int(np.count_nonzero(glob & non_plane))
            local = ~glob
            w_planes = (
                np.bincount(sw[local & plane], minlength=worlds)[:worlds] + g_planes
            )
            w_non = (
                np.bincount(sw[local & non_plane], minlength=worlds)[:worlds] + g_non
            )
            pairs = int(np.sum(w_planes * w_non))
            if worlds > 1:
                pairs -= (worlds - 1) * g_planes * g_non
            total += pairs * avg_cpp
        else:
            total += planes * (primitives * primitive_cpp + meshes * mesh_cpp)
    if getattr(model, "shape_contact_pair_count", 0) > 0:
        pair_total = int(model.shape_contact_pair_count) * max(avg_cpp, primitive_cpp)
        total = min(total, pair_total)
    return max(1000, total)


def shape_pairs_max(model, override: int | None = None) -> int:
    """Broad-phase pair capacity: the per-segment lower-triangle bound."""
    if override is not None:
        if override <= 0:
            raise ValueError(
                f"shape_pairs_max must be a positive integer or None, got {override}"
            )
        return int(override)
    count = model.shape_count
    if model.shape_world is None or count <= 1:
        return max(0, count * (count - 1) // 2)
    sw = model.shape_world.numpy()
    colliding = collide_mask(model)
    shared = int(np.count_nonzero((sw == -1) & colliding))
    total = 0
    for world in np.unique(sw[(sw >= 0) & colliding]):
        n = int(np.count_nonzero((sw == world) & colliding)) + shared
        total += n * (n - 1) // 2
    return max(0, total + shared * (shared - 1) // 2)


def world_map(shape_world: np.ndarray, colliding: np.ndarray):
    """Colliding shapes grouped by world, shared (-1) shapes appended to
    each world's slice, plus a final shared-only segment."""
    invalid = shape_world[shape_world < -1]
    if len(invalid):
        raise ValueError(
            f"Invalid world IDs detected: {np.unique(invalid).tolist()}. Only world "
            "ID -1 (global/shared) and non-negative IDs (0, 1, 2, ...) are supported."
        )
    valid = np.flatnonzero(colliding)
    worlds = shape_world[valid]
    shared = valid[worlds == -1]
    index_map, slice_ends = [], []
    for world in np.unique(worlds[worlds >= 0]):
        index_map += [valid[worlds == world], shared]
        slice_ends.append(sum(map(len, index_map)))
    index_map.append(shared)
    slice_ends.append(sum(map(len, index_map)))
    return (
        np.concatenate(index_map).astype(np.int32),
        np.asarray(slice_ends, dtype=np.int32),
    )


def has_hydroelastic_pairs(model) -> bool:
    """A contact pair of two hydroelastic shapes (Newton then builds hydroelastic SDF)."""
    hydro = (model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
    if not hydro.any():
        return False
    pairs = model.shape_contact_pairs.numpy().reshape(-1, 2)
    return bool(np.any(hydro[pairs[:, 0]] & hydro[pairs[:, 1]]))


class SapBuffers:
    """World map and scratch arrays of the segmented SAP broad phase."""

    sort_type = "segmented"
    sweep_thread_count_multiplier = 5

    def __init__(self, shape_world: np.ndarray, colliding: np.ndarray, device):
        index_map, slice_ends = world_map(shape_world, colliding)
        self.world_index_map = wp.array(index_map, dtype=wp.int32, device=device)
        self.world_slice_ends = wp.array(slice_ends, dtype=wp.int32, device=device)
        self.world_count = len(slice_ends)
        self.num_regular_worlds = max(0, len(slice_ends) - 1)
        sizes = np.diff(np.concatenate(([0], slice_ends)))
        self.max_shapes_per_world = int(max(0, sizes.max(initial=0)))
        total = self.world_count * self.max_shapes_per_world
        # Segmented sort uses the second half of keys and values as scratch.
        self.sap_projection_lower = wp.zeros(2 * total, dtype=wp.float32, device=device)
        self.sap_projection_upper = wp.zeros(total, dtype=wp.float32, device=device)
        self.sap_sort_index = wp.zeros(2 * total, dtype=wp.int32, device=device)
        self.sap_range = wp.zeros(total, dtype=wp.int32, device=device)
        self.sap_cumulative_sum = wp.zeros(total, dtype=wp.int32, device=device)
        segments = (
            np.arange(self.world_count + 1, dtype=np.int32) * self.max_shapes_per_world
        )
        self.segment_indices = wp.array(segments, dtype=wp.int32, device=device)


class HashTableBuffers:
    """Open-addressed key table: power-of-two capacity, empty keys, active list."""

    def __init__(self, capacity: int, device):
        self.capacity = 1 << max(0, int(capacity) - 1).bit_length()
        self.keys = wp.zeros(self.capacity, dtype=wp.uint64, device=device)
        self.keys.fill_(HASHTABLE_EMPTY_KEY)
        self.active_slots = wp.zeros(self.capacity + 1, dtype=wp.int32, device=device)


class ReducerBuffers:
    """Global mesh-contact buffer and its reduction hashtable."""

    values_per_key = VALUES_PER_KEY

    def __init__(self, capacity: int, device, hashtable_size_factor: float):
        factor = float(hashtable_size_factor)
        if not factor > 0.0:
            raise ValueError(f"hashtable_size_factor must be > 0.0, got {factor}")
        self.capacity = capacity
        self.position_depth = wp.zeros(capacity, dtype=wp.vec4, device=device)
        self.normal = wp.zeros(capacity, dtype=wp.vec2, device=device)
        self.shape_pairs = wp.zeros(capacity, dtype=wp.vec2i, device=device)
        self.contact_fingerprints = wp.zeros(capacity, dtype=wp.int32, device=device)
        self.exported_flags = wp.zeros(capacity, dtype=wp.int32, device=device)
        self.contact_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.ht_insert_failures = wp.zeros(1, dtype=wp.int32, device=device)
        self.hashtable = HashTableBuffers(max(int(capacity * factor), 1024), device)
        values = self.hashtable.capacity * self.values_per_key
        self.ht_values = wp.zeros(values, dtype=wp.uint64, device=device)
        self._empty = {
            dtype: wp.zeros(0, dtype=dtype, device=device)
            for dtype in (wp.float32, wp.int32, wp.vec3)
        }

    def data(self) -> GlobalContactReducerData:
        """The kernel argument struct; hydroelastic fields are empty."""
        f, i, v = (self._empty[t] for t in (wp.float32, wp.int32, wp.vec3))
        d = GlobalContactReducerData()
        d.position_depth, d.normal, d.shape_pairs = (
            self.position_depth,
            self.normal,
            self.shape_pairs,
        )
        d.contact_count, d.capacity = self.contact_count, self.capacity
        d.contact_fingerprints = self.contact_fingerprints
        d.contact_area, d.contact_nbin_entry, d.entry_k_eff = f, i, f
        d.agg_force, d.agg_depth_volume, d.weighted_pos_sum = v, v, v
        d.weight_sum, d.total_depth_reduced, d.total_normal_reduced = f, f, v
        d.ht_keys, d.ht_values = self.hashtable.keys, self.ht_values
        d.ht_active_slots = self.hashtable.active_slots
        d.ht_insert_failures = self.ht_insert_failures
        d.ht_capacity, d.ht_values_per_key = (
            self.hashtable.capacity,
            self.values_per_key,
        )
        d.deterministic = 0
        return d


class NarrowBuffers:
    """Routed pair lists, counters and launch geometry of the narrow phase."""

    def __init__(
        self,
        *,
        max_candidate_pairs: int,
        max_triangle_pairs: int,
        shape_aabb_lower,
        shape_aabb_upper,
        shape_voxel_resolution,
        has_meshes: bool,
        verify_buffers: bool,
        hashtable_size_factor: float,
        device,
    ):
        dev = wp.get_device(device)
        self.device = device
        self.max_candidate_pairs = max_candidate_pairs
        self.max_triangle_pairs = max_triangle_pairs
        self.has_meshes = has_meshes
        # Reduction serves the mesh-triangle path only.
        self.reduce_contacts = has_meshes
        self.verify_buffers = verify_buffers
        self.shape_aabb_lower = shape_aabb_lower
        self.shape_aabb_upper = shape_aabb_upper
        self.shape_voxel_resolution = shape_voxel_resolution
        # CPU kernels see wp.block_dim() == 1 (Warp GH-1413).
        self.tile_size_mesh_convex = 1 if dev.is_cpu else 128
        self.tile_size_mesh_mesh = MESH_SDF_BLOCK_DIM
        self.tile_size_mesh_plane = 512
        self.block_dim = 1 if dev.is_cpu else 128
        self.global_contact_reducer = (
            ReducerBuffers(max_triangle_pairs, device, hashtable_size_factor)
            if has_meshes
            else None
        )

        # One counter array: gjk[, mesh, triangle, mesh_plane,
        # mesh_plane_vertex, mesh_mesh].
        counters = wp.zeros(6 if has_meshes else 1, dtype=wp.int32, device=device)
        self._counter_array = counters
        self.gjk_candidate_pairs_count = counters[0:1]
        names = (
            "shape_pairs_mesh_count",
            "triangle_pairs_count",
            "shape_pairs_mesh_plane_count",
            "mesh_plane_vertex_total_count",
            "shape_pairs_mesh_mesh_count",
        )
        for k, name in enumerate(names):
            setattr(self, name, counters[1 + k : 2 + k] if has_meshes else None)

        def pairs(dtype=wp.vec2i, n=max_candidate_pairs):
            return wp.zeros(n, dtype=dtype, device=device) if has_meshes else None

        self.gjk_candidate_pairs = wp.zeros(
            max_candidate_pairs, dtype=wp.vec2i, device=device
        )
        self.shape_pairs_mesh = pairs()
        self.triangle_pairs = pairs(wp.vec3i, max_triangle_pairs)
        self.shape_pairs_mesh_plane = pairs()
        self.shape_pairs_mesh_plane_cumsum = pairs(wp.int32)
        self.shape_pairs_mesh_mesh = pairs()
        # Edge sentinels for models without edge data (indexed by shape).
        shapes = max(shape_aabb_lower.shape[0], 1)
        self._empty_edge_indices = wp.zeros(1, dtype=wp.vec2i, device=device)
        self._empty_edge_range = wp.full(shapes, (-1, 0), dtype=wp.vec2i, device=device)

        limit = dev.sm_count * 4 if dev.is_cuda else 256
        blocks = (max_candidate_pairs + self.block_dim - 1) // self.block_dim
        self.num_tile_blocks = max(256, min(blocks, limit))
        self.total_num_threads = self.block_dim * self.num_tile_blocks
        target = (dev.sm_count * 4 if dev.is_cuda else 64) if has_meshes else None
        for kind in ("mesh_mesh", "mesh_plane"):
            setattr(self, f"num_{kind}_blocks", target or self.num_tile_blocks)
            setattr(self, f"{kind}_target_blocks", target or self.num_tile_blocks)
            for part in ("block_offsets", "block_counts", "weight_prefix_sums"):
                setattr(
                    self, f"{kind}_{part}", pairs(wp.int32, max_candidate_pairs + 1)
                )
