# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Analytic plane/solid witnesses (the rigid solver conventions)."""

from functools import lru_cache

import warp as wp

from .contact_math import contact_frame
from .primitive_contact_writer import write_contact
from .rigid_primitive_contacts import _plane_cylinder
from .rigid_types import Geom, vec5


@wp.func
def plane_ellipsoid_witness(plane: Geom, solid: Geom):
    # The ellipsoid is a scaled, rotated unit sphere. Pull the plane normal
    # back through that transform, then map its opposite support point out.
    normal = plane.normal
    direction = wp.cw_mul(wp.transpose(solid.rot) @ normal, solid.size)
    support = wp.cw_mul(-wp.normalize(direction), solid.size)
    witness = solid.pos + solid.rot @ support
    distance = wp.dot(normal, witness - plane.pos)
    return distance, witness - normal * distance * 0.5


@wp.func
def _box_witness(plane: Geom, solid: Geom, center_height: float, feature: int):
    # The three low bits of the feature ID select the signs of x, y and z.
    vertex = wp.vec3()
    for axis in range(3):
        vertex[axis] = wp.where(
            feature & (1 << axis), solid.size[axis], -solid.size[axis]
        )
    offset = solid.rot * vertex
    distance = center_height + wp.dot(plane.normal, offset)
    return distance, offset + solid.pos - 0.5 * plane.normal * distance


@lru_cache(maxsize=None)
def plane_solid_wrapper(is_box):
    @wp.func
    def collide(
        capacity: int,
        plane: Geom,
        solid: Geom,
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
        frame = contact_frame(plane.normal)
        if wp.static(is_box):
            height = wp.dot(solid.pos - plane.pos, plane.normal)
        else:
            # Use the application's stable manifold directly, independent of
            # whether its compatibility hook was installed on the upstream module.
            axis = wp.vec3(solid.rot[0, 2], solid.rot[1, 2], solid.rot[2, 2])
            distances, points, _ = _plane_cylinder(
                plane.normal, plane.pos, solid.pos, axis, solid.size[0], solid.size[1]
            )
        for feature in range(wp.static(8 if is_box else 4)):
            if wp.static(is_box):
                distance, point = _box_witness(plane, solid, height, feature)
            else:
                distance, point = distances[feature], points[feature]
            write_contact(
                capacity,
                feature,
                distance,
                point,
                frame,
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
