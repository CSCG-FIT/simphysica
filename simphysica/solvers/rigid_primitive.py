# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Sphere/capsule and plane/mesh contacts in the rigid solver narrowphase.

Every the rigid solver primitive pair family has a local callback; all use the
same material inputs, buffer and allocation counter.
"""

from functools import lru_cache

import warp as wp

from .box_box import box_box_wrapper
from .box_round import box_round_wrapper
from .capbox_sphcyl import capbox_sphcyl_wrapper
from .contact_math import contact_frame
from .plane_mesh import plane_mesh_wrapper
from .plane_solids import plane_ellipsoid_witness, plane_solid_wrapper
from .primitive_contact_writer import write_contact
from .primitive_dispatch import make_kernel
from .rigid_convex import _pair_type_index
from .rigid_types import Geom, GeomType, vec5


@wp.func
def _capsule_axis(cap: Geom):
    return wp.vec3(cap.rot[0, 2], cap.rot[1, 2], cap.rot[2, 2])


@wp.func
def _plane_capsule_frame(n: wp.vec3, axis: wp.vec3):
    projected = axis - n * wp.dot(n, axis)
    magnitude = wp.length(projected)
    tangent = wp.vec3(0.0, 0.0, 1.0)
    if magnitude >= 0.5:
        tangent = projected / magnitude
    elif wp.abs(n[1]) < 0.5:
        tangent = wp.vec3(0.0, 1.0, 0.0)
    return wp.matrix_from_rows(n, tangent, wp.cross(n, tangent))


@lru_cache(maxsize=None)
def _round_wrapper(is_plane, is_capsule, is_ellipsoid=False):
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
        # A plane/capsule manifold is the two endpoint spheres (+axis first).
        for point in range(wp.static(2 if is_plane and is_capsule else 1)):
            center = wp.vec3(b.pos)
            if wp.static(is_capsule):
                axis = _capsule_axis(b)
                half = b.size[1]
                if wp.static(is_plane):
                    center += axis * wp.where(point == 0, half, -half)
                else:
                    center += axis * wp.clamp(wp.dot(axis, a.pos - b.pos), -half, half)
            if wp.static(is_plane):
                n = a.normal
                if wp.static(is_ellipsoid):
                    distance, pos = plane_ellipsoid_witness(a, b)
                else:
                    distance = wp.dot(center - a.pos, n) - b.size[0]
                    pos = center - n * (b.size[0] + 0.5 * distance)
                if wp.static(is_capsule):
                    frame = _plane_capsule_frame(n, _capsule_axis(b))
                else:
                    frame = contact_frame(n)
            else:
                separation = center - a.pos
                length = wp.length(separation)
                n = wp.vec3(1.0, 0.0, 0.0)
                if length != 0.0:
                    n = separation / length
                distance = length - (a.size[0] + b.size[0])
                pos = a.pos + n * (a.size[0] + 0.5 * distance)
                frame = contact_frame(n)
            write_contact(
                capacity,
                point,
                distance,
                pos,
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


@lru_cache(maxsize=None)
def _kernel(pairs):
    callbacks = []
    for a, b in pairs:
        if a in (GeomType.PLANE, GeomType.SPHERE) and b in (
            GeomType.SPHERE,
            GeomType.CAPSULE,
        ):
            callbacks.append(_round_wrapper(a == GeomType.PLANE, b == GeomType.CAPSULE))
        elif (a, b) in (
            (GeomType.SPHERE, GeomType.BOX),
            (GeomType.CAPSULE, GeomType.CAPSULE),
        ):
            callbacks.append(box_round_wrapper(b == GeomType.BOX))
        elif (a, b) in (
            (GeomType.CAPSULE, GeomType.BOX),
            (GeomType.SPHERE, GeomType.CYLINDER),
        ):
            callbacks.append(capbox_sphcyl_wrapper(a == GeomType.CAPSULE))
        elif (a, b) == (GeomType.PLANE, GeomType.ELLIPSOID):
            callbacks.append(_round_wrapper(True, False, True))
        elif a == GeomType.PLANE and b in (GeomType.CYLINDER, GeomType.BOX):
            callbacks.append(plane_solid_wrapper(b == GeomType.BOX))
        elif (a, b) == (GeomType.PLANE, GeomType.MESH):
            callbacks.append(plane_mesh_wrapper)
        elif (a, b) == (GeomType.BOX, GeomType.BOX):
            # Only present in collision_table when native convex CCD is disabled.
            callbacks.append(box_box_wrapper)
        else:
            raise NotImplementedError(
                f"no local primitive collision for {a.name}-{b.name}"
            )
    return make_kernel(pairs, tuple(callbacks))


# the rigid solver collision_primitive._PRIMITIVE_COLLISIONS order, which fixes
# the callback order within the kernel.
_PAIRS = (
    (GeomType.PLANE, GeomType.SPHERE),
    (GeomType.PLANE, GeomType.CAPSULE),
    (GeomType.PLANE, GeomType.ELLIPSOID),
    (GeomType.PLANE, GeomType.CYLINDER),
    (GeomType.PLANE, GeomType.BOX),
    (GeomType.PLANE, GeomType.MESH),
    (GeomType.SPHERE, GeomType.SPHERE),
    (GeomType.SPHERE, GeomType.CAPSULE),
    (GeomType.SPHERE, GeomType.CYLINDER),
    (GeomType.SPHERE, GeomType.BOX),
    (GeomType.CAPSULE, GeomType.CAPSULE),
    (GeomType.CAPSULE, GeomType.BOX),
    (GeomType.BOX, GeomType.BOX),
)


def primitive_narrowphase(m, d, ctx, collision_table):
    """Primitive contacts of the supplied pair table for the broadphase pairs."""
    pairs = tuple(
        key
        for key in _PAIRS
        if key in collision_table
        and m.geom_pair_type_count[_pair_type_index(len(GeomType), key[0], key[1])]
    )
    if not pairs:
        return
    contact = d.contact
    wp.launch(
        _kernel(pairs),
        dim=d.naconmax,
        device=d.ncollision.device,
        inputs=[
            m.geom_type,
            m.geom_condim,
            m.geom_dataid,
            m.geom_priority,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_size,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.geom_adhesion,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_graphadr,
            m.mesh_vert,
            m.mesh_graph,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.pair_dim,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_margin,
            m.pair_gap,
            m.pair_adhesion,
            m.pair_friction,
            d.geom_xpos,
            d.geom_xmat,
            d.naconmax,
            d.ncollision,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
        ],
        outputs=[
            contact.dist,
            contact.pos,
            contact.frame,
            contact.includemargin,
            contact.friction,
            contact.solref,
            contact.solreffriction,
            contact.solimp,
            contact.dim,
            contact.geom,
            contact.efc_address,
            contact.worldid,
            contact.type,
            contact.geomcollisionid,
            contact.adhesion,
            d.nacon,
        ],
    )
