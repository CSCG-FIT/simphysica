# ruff: noqa: UP018
# Explicit casts declare mutable Warp kernel locals.
# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Warp-cooperative convex support scans for the local.

One complete CUDA warp owns each GJK/MPR pair. Support searches distribute
vertices across lanes and choose the smallest vertex index on a tie, matching
the serial scan. Every lane runs the same reference GJK/MPR/manifold control
flow; only lane zero writes contacts. ``collision_narrow``'s GJK/MPR kernel
factory with ``lanes=32`` divides pair indexing and stride by 32; all support,
GJK/MPR, manifold and writer functions are the local ports.
"""

import warp as wp
from newton import GeoType, ShapeFlags

from .collision_contact_data import ContactData, ContactWriterData
from .collision_narrow import write_contact
from .collision_support import (
    GenericShapeData,
    SupportMapDataProvider,
    support_map,
    support_map_lean,
    unpack_mesh_ptr,
)


@wp.func_native(r"""
    float best = -1.0e10f;
    int index = 0;
#if defined(__CUDA_ARCH__)
    int lane = threadIdx.x & 31;
    for (int i = lane; i < points.shape[0]; i += 32) {
        float value = wp::dot(points[i], direction);
        if (value > best || (value == best && i < index)) {
            best = value; index = i;
        }
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(mask, best, offset);
        int other_index = __shfl_down_sync(mask, index, offset);
        if (lane + offset < 32 && (other > best || (other == best && other_index < index))) {
            best = other; index = other_index;
        }
    }
    return __shfl_sync(mask, index, 0);
#else
    for (int i = 0; i < points.shape[0]; ++i) {
        float value = wp::dot(points[i], direction);
        if (value > best) { best = value; index = i; }
    }
    return index;
#endif
""")
def cooperative_argmax(points: wp.array[wp.vec3], direction: wp.vec3) -> int: ...


@wp.func
def cooperative_support(
    geom: GenericShapeData, direction: wp.vec3, provider: SupportMapDataProvider
) -> wp.vec3:
    if geom.shape_type == GeoType.CONVEX_MESH:
        mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
        i = cooperative_argmax(mesh.points, wp.cw_mul(direction, geom.scale))
        return wp.cw_mul(mesh.points[i], geom.scale)
    return support_map(geom, direction, provider)


@wp.func
def cooperative_support_lean(
    geom: GenericShapeData, direction: wp.vec3, provider: SupportMapDataProvider
) -> wp.vec3:
    if geom.shape_type == GeoType.CONVEX_MESH:
        mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
        i = cooperative_argmax(mesh.points, wp.cw_mul(direction, geom.scale))
        return wp.cw_mul(mesh.points[i], geom.scale)
    return support_map_lean(geom, direction, provider)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return threadIdx.x & 31;
#else
    return 0;
#endif
""")
def lane_id() -> int: ...


@wp.func
def write_contact_lane0(
    contact: ContactData, writer: ContactWriterData, output_index: int
):
    if lane_id() == 0:
        write_contact(contact, writer, output_index)


def cooperative_eligible(model, device, block_dim: int, num_threads: int) -> bool:
    """CUDA, full-warp launch sizes and a collidable hull of >= 256 vertices.

    Otherwise the per-thread local GJK/MPR kernel is used. Shape metadata is
    read only at construction/refresh; the captured path has no host reads.
    """
    import numpy as np

    if not wp.get_device(device).is_cuda or block_dim % 32 or num_threads % 32:
        return False
    kinds, flags = model.shape_type.numpy(), model.shape_flags.numpy()
    eligible = np.flatnonzero(
        (kinds == int(GeoType.CONVEX_MESH))
        & ((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0)
    )
    return any(
        len(getattr(model.shape_source[i], "vertices", ())) >= 256 for i in eligible
    )
