# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Analytical capsule–box and sphere–cylinder manifolds.

Feature selection follows the rigid solver collision_primitive_core
(see LICENSE.MuJoCo-Warp). Contact admission is handled by the local writer.
"""

from functools import lru_cache

import warp as wp

from .box_round import _sphere_box
from .contact_math import contact_frame, safe_div
from .primitive_contact_writer import write_contact
from .rigid_types import MAXVAL, MINVAL, Geom, vec5


@wp.func
def _sphere_cylinder(a: Geom, b: Geom):
    axis = wp.vec3(b.rot[0, 2], b.rot[1, 2], b.rot[2, 2])
    radius, height = b.size[0], b.size[1]
    offset = a.pos - b.pos
    z = wp.dot(offset, axis)
    radial = offset - axis * z
    r2 = wp.dot(radial, radial)
    side = wp.abs(z) < height
    cap = r2 < radius * radius
    if side and cap:
        # Inside the cylinder: the closest face wins, side on ties.
        cap = height - wp.abs(z) < radius - wp.sqrt(r2)
        side = not cap
    if cap:
        outward = axis * wp.where(z > 0.0, 1.0, -1.0)
        base = b.pos + outward * height
        distance = wp.dot(a.pos - base, outward) - a.size[0]
        return distance, a.pos - outward * (a.size[0] + 0.5 * distance), -outward
    target = b.pos + axis * z
    other_radius = radius
    if not side:
        target = (
            b.pos
            + axis * (wp.sign(z) * height)
            + radial * (radius * safe_div(1.0, wp.sqrt(r2)))
        )
        other_radius = 0.0
    delta = target - a.pos
    length = wp.length(delta)
    n = wp.vec3(1.0, 0.0, 0.0)
    if length != 0.0:
        n = delta / length
    distance = length - (a.size[0] + other_radius)
    return distance, a.pos + n * (a.size[0] + 0.5 * distance), n


@wp.func
def _capsule_coordinates(p: wp.vec3, axis: wp.vec3, h: float, size: wp.vec3):
    """Axis coordinates of the selected witnesses in [-1, 1], or -4 if absent."""
    step = axis * h
    best = float(1.0e32)
    primary = float(-4.0)
    face = int(-1)
    kind = int(-4)
    # Endpoint against a face, or inside. Ties retain the negative end.
    for sign in range(-1, 2, 2):
        end = p + float(sign) * step
        projected = wp.max(-size, wp.min(size, end))
        outside = int(0)
        which = int(-1)
        for j in range(3):
            if end[j] != projected[j]:
                outside += 1
                which = j
        score = wp.length_sq(projected - end)
        if outside <= 1 and score < best:
            best = score
            primary = float(sign)
            face = which
            kind = sign - 2

    corner = int(0)
    edge = int(0)
    along_edge = float(0.0)
    # Compare the twelve box edges in their canonical bit-coded corner order.
    for mask in range(8):
        for j in range(3):
            if mask & (1 << j):
                continue
            c = wp.vec3()
            for k in range(3):
                c[k] = wp.where(mask & (1 << k), size[k], -size[k])
            c[j] = 0.0
            diff = c - p
            u, v = -size[j] * diff[j], wp.dot(step, diff)
            aa, ab, bb = size[j] * size[j], -size[j] * step[j], h * h
            det = aa * bb - ab * ab
            if wp.abs(det) < MINVAL:
                continue
            inv = 1.0 / det
            s, t = (bb * u - ab * v) * inv, (aa * v - ab * u) * inv
            fs, ft = int(1), int(1)
            if s > 1.0 or s < -1.0:
                fs = wp.where(s > 1.0, 2, 0)
                s = wp.clamp(s, -1.0, 1.0)
                t = safe_div(v - ab * s, bb)
            if t > 1.0 or t < -1.0:
                ft = wp.where(t > 1.0, 2, 0)
                t = wp.clamp(t, -1.0, 1.0)
                s = safe_div(u - ab * t, aa)
                if s > 1.0 or s < -1.0:
                    fs = wp.where(s > 1.0, 2, 0)
                    s = wp.clamp(s, -1.0, 1.0)
            diff -= step * t
            diff[j] += size[j] * s
            score = wp.length_sq(diff)
            if score < best - MINVAL:
                best = score
                primary, along_edge = t, s
                kind = fs * 3 + ft
                edge = j
                corner = mask + (1 << j) * (kind // 6)

    second_delta = float(-4.0)
    bits = int(step[0] > 0.0) + 2 * int(step[1] > 0.0) + 4 * int(step[2] > 0.0)
    if kind >= 0 and kind // 3 != 1:
        # A corner may support a second point along an incident edge or face.
        code = bits ^ corner
        if code != 0 and code != 7:
            direction = float(1.0)
            if code != 1 and code != 2 and code != 4:
                code = 7 - code
                direction = -1.0
            j = wp.where(code == 1, 0, wp.where(code == 2, 1, 2))
            k, other = (j + 1) % 3, (j + 2) % 3
            if axis[j] * axis[j] > 0.5:
                second_delta = direction * wp.min(
                    1.0 - direction * primary, 2.0 * safe_div(size[j], wp.abs(step[j]))
                )
            else:
                span = 2.0 * wp.min(
                    safe_div(size[k], wp.abs(step[k])),
                    safe_div(size[other], wp.abs(step[other])),
                )
                second_delta = -direction * wp.min(1.0 + direction * primary, span)
    elif kind >= 0:
        code = (bits ^ corner) & (7 - (1 << edge))
        if code == 1 or code == 2 or code == 4:
            k, other = (edge + 1) % 3, (edge + 2) % 3
            if wp.abs(axis[k]) > wp.abs(axis[other]):
                k = other
            other = 3 - edge - k
            towards = (code & (1 << other)) != 0
            direction = wp.where(towards, 1.0, -1.0)
            span = wp.min(
                1.0 - direction * primary,
                2.0 * safe_div(size[other], wp.abs(step[other])),
            )
            edge_room = wp.where(
                ((bits & (1 << edge)) != 0) == towards,
                1.0 - along_edge,
                1.0 + along_edge,
            )
            second_delta = direction * wp.min(
                span, size[edge] * safe_div(edge_room, wp.abs(step[edge]))
            )
    elif kind != -4 and face != -1:
        direction = wp.where(kind == -3, 1.0, -1.0)
        span = float(2.0)
        end = p - step * direction
        for j in range(3):
            if j != face:
                inv = safe_div(direction, step[j])
                for sign in range(1, -2, -2):
                    boundary = (float(sign) * size[j] - end[j]) * inv
                    if 0.0 < boundary and boundary < span:
                        span = boundary
        second_delta = direction * span
    secondary = wp.where(second_delta > -3.0, primary + second_delta, -4.0)
    return wp.vec2(primary, secondary)


@lru_cache(maxsize=None)
def capbox_sphcyl_wrapper(is_capsule_box):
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
        if wp.static(is_capsule_box):
            inv = wp.transpose(b.rot)
            p = inv @ (a.pos - b.pos)
            axis = inv @ wp.vec3(a.rot[0, 2], a.rot[1, 2], a.rot[2, 2])
            coordinates = _capsule_coordinates(p, axis, a.size[1], b.size)
        for slot in range(wp.static(2 if is_capsule_box else 1)):
            distance = float(MAXVAL)
            midpoint, normal = wp.vec3(), wp.vec3()
            if wp.static(is_capsule_box):
                t = coordinates[slot]
                if t != -4.0:
                    witness = Geom()
                    witness.pos = b.rot @ (p + (axis * a.size[1]) * t) + b.pos
                    witness.size = a.size
                    distance, midpoint, normal = _sphere_box(witness, b)
            else:
                distance, midpoint, normal = _sphere_cylinder(a, b)
            write_contact(
                capacity,
                slot,
                distance,
                midpoint,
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
