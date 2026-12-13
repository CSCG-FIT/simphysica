# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Emit rigid contacts from local primitive geometry into the rigid solver buffers.

Material combination is performed by the enclosing narrowphase kernel. This
writer only classifies and stores the supplied contact (see LICENSE.MuJoCo-Warp).
"""

import warp as wp

from .rigid_types import ContactType, vec5


@wp.func
def write_contact(
    capacity: int,
    feature: int,
    distance: float,
    position: wp.vec3,
    frame: wp.mat33,
    margin: float,
    gap: float,
    dimension: int,
    friction: vec5,
    solref: wp.vec2,
    solreffriction: wp.vec2,
    solimp: vec5,
    adhesion: float,
    geoms: wp.vec2i,
    pair: wp.vec2i,
    world: int,
    distances: wp.array[float],
    positions: wp.array[wp.vec3],
    frames: wp.array[wp.mat33],
    margins: wp.array[float],
    frictions: wp.array[vec5],
    refs: wp.array[wp.vec2],
    tangent_refs: wp.array[wp.vec2],
    impedances: wp.array[vec5],
    dimensions: wp.array[int],
    geometry_ids: wp.array[wp.vec2i],
    row_addresses: wp.array2d[int],
    worlds: wp.array[int],
    kinds: wp.array[int],
    features: wp.array[int],
    adhesions: wp.array[float],
    attempted: wp.array[int],
) -> int:
    within_gap = distance < margin + gap
    if pair[1] == -1 and (pair[0] == -2 or not within_gap):
        return 0

    # All worlds share one contact buffer. Count requested records even when
    # storage runs out; overflow must leave the retained records untouched.
    slot = wp.atomic_add(attempted, 0, 1)
    if slot >= capacity:
        return 0

    flags = int(0)
    if pair[0] >= -1 and within_gap:
        flags |= ContactType.CONSTRAINT
    if pair[1] >= 0:
        flags |= ContactType.SENSOR

    distances[slot] = distance
    positions[slot] = position
    frames[slot] = frame
    geometry_ids[slot] = geoms
    worlds[slot] = world
    features[slot] = feature
    kinds[slot] = flags
    margins[slot] = margin
    dimensions[slot] = wp.where(adhesion != 0.0 and distance >= margin, 1, dimension)
    frictions[slot] = friction
    refs[slot] = solref
    tangent_refs[slot] = solreffriction
    impedances[slot] = solimp
    adhesions[slot] = adhesion
    for col in range(row_addresses.shape[1]):
        row_addresses[slot, col] = -1

    # Detection permits inactive gap records. A sensor can additionally retain
    # a geometrically active record even when this pair has no constraint bit.
    return int(distance < margin or (adhesion != 0.0 and within_gap))
