# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""the local segmented sweep-and-prune for rigid shape candidates.

``collision_buffers.SapBuffers`` holds the collidable-shape/world map
and the preallocated scratch arrays (Newton's ``BroadPhaseSAP`` layout, or a
``BroadPhaseSAP`` itself); ``collision_pipeline`` passes the sorted
exclusion list and the world-space AABBs (already expanded by the effective
gap). This module owns the runtime projection, sweep ranges and pair
filtering, using Warp's segmented radix sort and scan.
"""

import warp as wp
from newton import BodyFlags


@wp.func
def _segment_start(ends: wp.array[int], s: int):
    if s > 0:
        return ends[s - 1]
    return 0


@wp.kernel(enable_backward=False)
def _project(
    axis: wp.vec3,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gaps: wp.array[float],
    ids: wp.array[int],
    ends: wp.array[int],
    stride: int,
    lo: wp.array[float],
    hi: wp.array[float],
    order: wp.array[int],
):
    s, i = wp.tid()
    base = _segment_start(ends, s)
    k = s * stride + i
    if base + i >= ends[s]:
        lo[k] = 1.0e30
        hi[k] = 1.0e30
        order[k] = -1
        return
    shape = ids[base + i]
    a, b = lower[shape], upper[shape]
    half = 0.5 * (b - a)
    if gaps.shape[0]:
        half += wp.vec3(gaps[shape])
    center = wp.dot(axis, 0.5 * (a + b))
    radius = wp.dot(axis, half)
    lo[k] = center - radius
    hi[k] = center + radius
    order[k] = i


@wp.kernel(enable_backward=False)
def _ranges(
    ends: wp.array[int],
    stride: int,
    lo: wp.array[float],
    hi: wp.array[float],
    order: wp.array[int],
    widths: wp.array[int],
):
    s, i = wp.tid()
    first = s * stride
    k = first + i
    n = ends[s] - _segment_start(ends, s)
    if i >= n or order[k] < 0:
        widths[k] = 0
        return
    # Pinned SAP uses a strict lower_bound on the projected upper endpoint,
    # although the final Cartesian AABB test itself includes touching boxes.
    end = hi[first + order[k]]
    left = i + 1
    right = n
    while left < right:
        mid = (left + right) >> 1
        if lo[first + mid] < end:
            left = mid + 1
        else:
            right = mid
    widths[k] = left - (i + 1)


@wp.func
def _excluded(a: int, b: int, pairs: wp.array[wp.vec2i], count: int):
    left = int(0)
    right = count
    while left < right:
        mid = (left + right) >> 1
        p = pairs[mid]
        if p[0] == a and p[1] == b:
            return True
        if p[0] < a or (p[0] == a and p[1] < b):
            left = mid + 1
        else:
            right = mid
    return False


@wp.func
def _immovable(body: int, flags: wp.array[int]):
    if body < 0:
        return True
    if flags.shape[0]:
        return (flags[body] & int(BodyFlags.KINEMATIC)) != 0
    return False


@wp.func
def _accept(
    a: int,
    b: int,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gaps: wp.array[float],
    groups: wp.array[int],
    worlds: wp.array[int],
    global_segment: bool,
    excluded: wp.array[wp.vec2i],
    n_excluded: int,
    bodies: wp.array[int],
    flags: wp.array[int],
    include_immovable: bool,
):
    if a == b:
        return False
    wa, wb = worlds[a], worlds[b]
    if (wa != wb and wa != -1 and wb != -1) or (
        wa == -1 and wb == -1 and not global_segment
    ):
        return False
    ga, gb = groups[a], groups[b]
    if ga == 0 or gb == 0 or (ga > 0 and gb > 0 and ga != gb) or (ga < 0 and ga == gb):
        return False
    if not include_immovable and bodies.shape[0]:
        if _immovable(bodies[a], flags) and _immovable(bodies[b], flags):
            return False
    if _excluded(a, b, excluded, n_excluded):
        return False
    gap = float(0.0)
    if gaps.shape[0]:
        gap = gaps[a] + gaps[b]
    for axis in range(3):
        if not (
            lower[a][axis] <= upper[b][axis] + gap
            and upper[a][axis] >= lower[b][axis] - gap
        ):
            return False
    return True


@wp.kernel(enable_backward=False)
def _sweep(
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gaps: wp.array[float],
    groups: wp.array[int],
    worlds: wp.array[int],
    ids: wp.array[int],
    ends: wp.array[int],
    order: wp.array[int],
    prefix: wp.array[int],
    stride: int,
    regular_segments: int,
    workers: int,
    excluded: wp.array[wp.vec2i],
    n_excluded: int,
    bodies: wp.array[int],
    flags: wp.array[int],
    include_immovable: bool,
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
):
    total = prefix.shape[0]
    task = wp.tid()
    while task < prefix[total - 1]:
        # Upper bound in the inclusive scan: which sorted interval owns task?
        left = int(0)
        right = total
        while left < right:
            mid = (left + right) >> 1
            if prefix[mid] <= task:
                left = mid + 1
            else:
                right = mid
        s = left // stride
        previous = int(0)
        if left > 0:
            previous = prefix[left - 1]
        other = left + 1 + task - previous
        base = _segment_start(ends, s)
        # Padding keys (1e30) can sort ahead of unusually large bounds.
        oi, oj = order[left], order[other]
        if oi < 0 or oj < 0:
            task += workers
            continue
        i, j = ids[base + oi], ids[base + oj]
        a, b = wp.min(i, j), wp.max(i, j)
        if _accept(
            a,
            b,
            lower,
            upper,
            gaps,
            groups,
            worlds,
            s >= regular_segments,
            excluded,
            n_excluded,
            bodies,
            flags,
            include_immovable,
        ):
            slot = wp.atomic_add(count, 0, 1)
            if slot < pairs.shape[0]:
                pairs[slot] = wp.vec2i(a, b)
        task += workers


def launch_sap(
    sap,
    shape_lower,
    shape_upper,
    shape_collision_group,
    shape_world,
    candidate_pair,
    candidate_pair_count,
    *,
    shape_body,
    body_flags,
    include_static_kinematic_pairs,
    filter_pairs,
    num_filter_pairs,
    device,
    shape_gap=None,
):
    """Segmented SAP over a ``SapBuffers`` (or ``BroadPhaseSAP``) world map and scratch.

    ``candidate_pair_count`` must already be zero (the fused AABB kernel
    clears it). ``CollisionPipeline`` AABBs are pre-expanded by the effective
    gaps, so the collision driver passes no ``shape_gap``.
    """
    dims = sap.world_count, sap.max_shapes_per_world
    total = dims[0] * dims[1]
    if not total:
        return
    kwargs = dict(device=device, record_tape=False)
    axis = wp.normalize(wp.vec3(0.5935, 0.7790, 0.1235))
    wp.launch(
        _project,
        dims,
        inputs=[
            axis,
            shape_lower,
            shape_upper,
            shape_gap,
            sap.world_index_map,
            sap.world_slice_ends,
            dims[1],
        ],
        outputs=[
            sap.sap_projection_lower,
            sap.sap_projection_upper,
            sap.sap_sort_index,
        ],
        **kwargs,
    )
    wp.utils.segmented_sort_pairs(
        sap.sap_projection_lower, sap.sap_sort_index, total, sap.segment_indices
    )
    wp.launch(
        _ranges,
        dims,
        inputs=[
            sap.world_slice_ends,
            dims[1],
            sap.sap_projection_lower,
            sap.sap_projection_upper,
            sap.sap_sort_index,
        ],
        outputs=[sap.sap_range],
        **kwargs,
    )
    wp.utils.array_scan(sap.sap_range, sap.sap_cumulative_sum, True)
    workers = int(sap.sweep_thread_count_multiplier * total)
    wp.launch(
        _sweep,
        workers,
        inputs=[
            shape_lower,
            shape_upper,
            shape_gap,
            shape_collision_group,
            shape_world,
            sap.world_index_map,
            sap.world_slice_ends,
            sap.sap_sort_index,
            sap.sap_cumulative_sum,
            dims[1],
            sap.num_regular_worlds,
            workers,
            filter_pairs,
            num_filter_pairs,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
        ],
        outputs=[candidate_pair, candidate_pair_count],
        **kwargs,
    )
