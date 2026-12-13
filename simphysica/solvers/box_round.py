# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Sphere–box and capsule–capsule contacts in the rigid solver convention.

Witness and feature ordering follow collision_primitive_core (LICENSE.MuJoCo-Warp).
"""

from functools import lru_cache

import warp as wp

from .contact_math import contact_frame
from .primitive_contact_writer import write_contact
from .rigid_types import MINVAL, Geom, vec5

_Mat23 = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


@wp.func
def _sphere_box(sphere: Geom, box: Geom):
    center = wp.transpose(box.rot) @ (sphere.pos - box.pos)
    surface = wp.max(-box.size, wp.min(box.size, center))
    offset = surface - center
    length = wp.length(offset)
    normal = wp.vec3()
    if length <= MINVAL:
        # For interior points use the nearest face; preserve the first face on
        # ties (-x, +x, -y, +y, -z, +z). Normal points from sphere to box.
        depth = 2.0 * (box.size[0] + box.size[1] + box.size[2])
        face = int(0)
        for i in range(6):
            axis = i // 2
            gap = wp.abs(
                wp.where(i % 2 == 0, -box.size[axis], box.size[axis]) - center[axis]
            )
            if gap < depth:
                face = i
                depth = gap
        normal[face // 2] = wp.where(face % 2 == 0, 1.0, -1.0)
        distance = -depth - sphere.size[0]
        midpoint = center + normal * (sphere.size[0] - depth) / 2.0
    else:
        normal = offset / length
        distance = length - sphere.size[0]
        midpoint = 0.5 * (surface + (center + normal * sphere.size[0]))
    return distance, box.pos + box.rot @ midpoint, box.rot @ normal


@wp.func
def _segment_coordinate(numerator: float, squared_extent: float):
    # A zero-length segment has just one witness, irrespective of coordinate.
    if squared_extent == 0.0:
        return 0.0
    return wp.clamp(numerator / squared_extent, -1.0, 1.0)


@wp.func
def _capsule_pair(a: Geom, b: Geom, margin: float):
    u = wp.vec3(a.rot[0, 2], a.rot[1, 2], a.rot[2, 2]) * a.size[1]
    v = wp.vec3(b.rot[0, 2], b.rot[1, 2], b.rot[2, 2]) * b.size[1]
    origin = a.pos - b.pos
    aa, ab, bb = wp.dot(u, u), -wp.dot(u, v), wp.dot(v, v)
    au, bv = -wp.dot(u, origin), wp.dot(v, origin)
    determinant = aa * bb - ab * ab
    skew = wp.abs(determinant) >= MINVAL
    distances = wp.vec2(wp.inf, wp.inf)
    midpoints = _Mat23()
    normals = _Mat23()
    retained = int(0)
    for i in range(wp.where(skew, 1, 4)):
        if retained >= 2:
            break
        if skew:
            # Constrain the closest points of the two infinite lines to their segments.
            inv = 1.0 / determinant
            s = (bb * au - ab * bv) * inv
            t = (aa * bv - ab * au) * inv
            if s > 1.0 or s < -1.0:
                s = wp.clamp(s, -1.0, 1.0)
                t = (bv - ab * s) / bb
            if t > 1.0 or t < -1.0:
                t = wp.clamp(t, -1.0, 1.0)
                s = _segment_coordinate(au - ab * t, aa)
        else:
            # Parallel case: test a+, a-, b+, b- in order. Slot IDs are
            # compressed after the margin test, not the endpoint ordinal.
            endpoint = wp.where(i % 2 == 0, 1.0, -1.0)
            if i < 2:
                s = endpoint
                t = _segment_coordinate(bv - ab * s, bb)
            else:
                t = endpoint
                s = _segment_coordinate(au - ab * t, aa)
        p = a.pos + u * s
        q = b.pos + v * t
        separation = q - p
        length = wp.length(separation)
        distance = length - (a.size[0] + b.size[0])
        if distance <= margin:
            normal = wp.vec3(1.0, 0.0, 0.0)
            if length != 0.0:
                normal = separation / length
            distances[retained] = distance
            normals[retained] = normal
            midpoints[retained] = p + normal * (a.size[0] + 0.5 * distance)
            retained += 1
    return distances, midpoints, normals


@lru_cache(maxsize=None)
def box_round_wrapper(is_box):
    @wp.func
    def collide(
        capacity: int,
        a: Geom,
        b: Geom,
        world: int,
        margin: float,
        gap: float,
        dimension: int,
        friction: vec5,
        solref: wp.vec2,
        solreffriction: wp.vec2,
        solimp: vec5,
        adhesion: float,
        geoms: wp.vec2i,
        pairid: wp.vec2i,
        dist_out: wp.array[float],
        pos_out: wp.array[wp.vec3],
        frame_out: wp.array[wp.mat33],
        margin_out: wp.array[float],
        friction_out: wp.array[vec5],
        ref_out: wp.array[wp.vec2],
        tanref_out: wp.array[wp.vec2],
        imp_out: wp.array[vec5],
        dim_out: wp.array[int],
        geom_out: wp.array[wp.vec2i],
        efc_out: wp.array2d[int],
        world_out: wp.array[int],
        type_out: wp.array[int],
        collisionid_out: wp.array[int],
        adhesion_out: wp.array[float],
        count: wp.array[int],
    ):
        if wp.static(not is_box):
            distances, positions, normals = _capsule_pair(a, b, margin)
        for slot in range(wp.static(1 if is_box else 2)):
            if wp.static(is_box):
                distance, pos, normal = _sphere_box(a, b)
            else:
                distance, pos, normal = distances[slot], positions[slot], normals[slot]
            write_contact(
                capacity,
                slot,
                distance,
                pos,
                contact_frame(normal),
                margin,
                gap,
                dimension,
                friction,
                solref,
                solreffriction,
                solimp,
                adhesion,
                geoms,
                pairid,
                world,
                dist_out,
                pos_out,
                frame_out,
                margin_out,
                friction_out,
                ref_out,
                tanref_out,
                imp_out,
                dim_out,
                geom_out,
                efc_out,
                world_out,
                type_out,
                collisionid_out,
                adhesion_out,
                count,
            )

    return collide
