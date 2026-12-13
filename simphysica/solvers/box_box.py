# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Analytical box–box contacts for the NATIVECCD-disabled primitive path.

GPU Warp implementation of the rigid contact kernel.
(see LICENSE.MuJoCo-Warp). Keep axis/vertex traversal and comparisons in the
reference order: ties can change the feature IDs used by contact sensors.
Geometry runs entirely here; the dispatcher supplies mixed materials and our
shared contact writer owns detection flags, capacity and EFC addresses.
"""

from typing import Tuple

import warp as wp

from .contact_math import contact_frame
from .primitive_contact_writer import write_contact
from .rigid_types import MAXVAL, MINVAL, Geom, vec5

wp.set_module_options({"enable_backward": False})

vec8f = wp.types.vector(length=8, dtype=wp.float32)
mat83f = wp.types.matrix(shape=(8, 3), dtype=wp.float32)


# A box-box contact manifold is computed in two stages, following rigid rigid_BoxBox
# (engine_collision_box.c).
#
# Stage 1, separating-axis test: find the axis of maximum separation among the 15 candidate
# directions (3 face normals per box, 9 cross products of edge directions). If the boxes are
# separated by more than margin along any candidate axis there is no contact. Face axes are
# preferred over edge axes on near-ties: a face axis yields a multi-point manifold, which the
# solver strongly prefers over a single edge contact of nearly identical depth.
#
# Stage 2, manifold generation, depends on the kind of winning axis:
#  - face axis: the owner of the face is the reference box. The face of the other (incident)
#    box least aligned with the reference normal is clipped against the four side planes of
#    the reference face (Sutherland-Hodgman). Every clipped vertex within the margin band
#    becomes a contact. Depth is the distance between the surfaces along the reference
#    normal; contact position is midway between the surfaces along the normal, so it lies
#    inside the intersection of the margin-inflated boxes.
#  - edge axis: the contact is at the midpoint of the closest-point pair between the two
#    supporting edge segments, with depth measured along the separating axis.
#
# Every surviving clipped vertex becomes a contact, so a face manifold carries at most
# _BOXBOX_MAXVERT points.

# Rounding scales, in units of float32 epsilon (rigid mjUSESINGLE values). Supports are
# sums of products of box extents with rotation entries, so their absolute error is
# proportional to the extents: _BOXBOX_SEPEPS multiplies the summed half-sizes. The rest are
# dimensionless.
_BOXBOX_SEPEPS = 1e-6  # slack on the separation tests, times the box scale
_BOXBOX_PAREPS = 1e-7  # sin^2 below which an edge-cross axis is noise
_BOXBOX_SGNEPS = 1e-5  # axis component below which a support corner is ambiguous
_BOXBOX_DUPEPS = 1e-10  # squared relative radius for clip-vertex deduplication

# relative penalty applied to edge-axis separation on near-ties with the best face axis
_BOXBOX_EDGEBIAS = 1e-6

# vertex capacity for face clipping: clipping a convex polygon against a half-plane adds at
# most one vertex, so a 4-gon clipped by 4 half-planes has at most 8 vertices, each of which
# may become a contact; the capacity checks in _box_box_clip guard against rounding
_BOXBOX_MAXVERT = 8


@wp.func
def _box_box_clip(
    # In:
    nin: int,
    poly: mat83f,
    coord: int,
    sign: float,
    limit: float,
) -> Tuple[int, mat83f]:
    """Clips a polygon against the half-plane sign * v[coord] <= limit.

    Vertices are (x, y, z) with z interpolated as an attribute. When every vertex
    is already
    inside, the polygon is returned untouched.

    Args:
      nin: Number of input vertices.
      poly: Input polygon vertices (one per row).
      coord: Clipping coordinate (0 or 1).
      sign: Half-plane orientation (+1 or -1).
      limit: Half-plane offset.

    Returns:
      - Number of output vertices.
      - Output polygon vertices (one per row).
    """
    d = vec8f()
    all_inside = bool(True)
    for k in range(nin):
        d[k] = sign * poly[k, coord] - limit
        if not (d[k] <= 0.0):
            all_inside = False
    if all_inside:
        return nin, poly

    out = mat83f()
    nout = int(0)
    for k in range(nin):
        k1 = wp.where(k + 1 == nin, 0, k + 1)
        dp = d[k]
        dq = d[k1]

        # emit p if inside
        if dp <= 0.0 and nout < _BOXBOX_MAXVERT:
            out[nout] = poly[k]
            nout += 1

        # emit intersection if the edge strictly crosses the plane
        if (
            (dp < 0.0 and dq > 0.0) or (dp > 0.0 and dq < 0.0)
        ) and nout < _BOXBOX_MAXVERT:
            p = poly[k]
            q = poly[k1]
            t = dp / (dp - dq)
            out[nout] = wp.vec3(
                p[0] + t * (q[0] - p[0]),
                p[1] + t * (q[1] - p[1]),
                p[2] + t * (q[2] - p[2]),
            )
            nout += 1

    return nout, out


@wp.func
def box_box(
    # In:
    box1_pos: wp.vec3,
    box1_rot: wp.mat33,
    box1_size: wp.vec3,
    box2_pos: wp.vec3,
    box2_rot: wp.mat33,
    box2_size: wp.vec3,
    margin: float,
) -> Tuple[int, vec8f, mat83f, wp.vec3]:
    """Core contact geometry calculation for box-box collision.

    Port of rigid rigid_BoxBox: separating-axis test with face-axis preference,
    followed by
    incident-face clipping (face axis) or a closest-point edge-edge contact (edge
    axis).

    Args:
      box1_pos: Center position of the first box.
      box1_rot: Rotation matrix of the first box.
      box1_size: Half-extents of the first box along each axis.
      box2_pos: Center position of the second box.
      box2_rot: Rotation matrix of the second box.
      box2_size: Half-extents of the second box along each axis.
      margin: Collision tolerance (margin + gap): contacts with dist <= margin are
        reported.

    Returns:
      - Number of contacts.
      - Vector of contact distances (MAXVAL for unpopulated contacts).
      - Matrix of contact positions (one per row).
      - Contact normal vector, pointing from box1 to box2 (shared by all
      contacts).
    """
    contact_dist = vec8f(MAXVAL)
    contact_pos = mat83f()
    contact_normal = wp.vec3(0.0)

    # rot: box2 axes in box1 frame (columns); pos21: box2 center in box1 frame;
    # pos12: box1 center in box2 frame
    pos21 = wp.transpose(box1_rot) @ (box2_pos - box1_pos)
    pos12 = wp.transpose(box2_rot) @ (box1_pos - box2_pos)
    rot = wp.transpose(box1_rot) @ box2_rot
    rotabs = wp.matrix_from_rows(wp.abs(rot[0]), wp.abs(rot[1]), wp.abs(rot[2]))

    # ------------------------------ stage 1: separating-axis test

    # the separation tests decide contact against no contact, so they carry rounding slack:
    # without it a box pair that genuinely overlaps by less than the rounding error of its
    # own support evaluation is reported as separated, and the boxes pass through each other
    septol = margin + _BOXBOX_SEPEPS * (
        box1_size[0]
        + box1_size[1]
        + box1_size[2]
        + box2_size[0]
        + box2_size[1]
        + box2_size[2]
    )

    # best separation so far (most positive; negative = penetration), and the winning axis:
    # code 0..2 face of box1, 3..5 face of box2, >= 6 edge pair (i, j) as 6 + 3 * i + j
    sep_best = float(-MAXVAL)
    code = int(-1)

    # face axes of box1: candidate normal is axis i of box1
    for i in range(3):
        radius2 = (
            rotabs[i, 0] * box2_size[0]
            + rotabs[i, 1] * box2_size[1]
            + rotabs[i, 2] * box2_size[2]
        )
        sep = wp.abs(pos21[i]) - box1_size[i] - radius2
        if sep > septol:
            return 0, contact_dist, contact_pos, contact_normal
        if sep > sep_best:
            sep_best = sep
            code = i

    # face axes of box2: candidate normal is axis j of box2
    for j in range(3):
        radius1 = (
            rotabs[0, j] * box1_size[0]
            + rotabs[1, j] * box1_size[1]
            + rotabs[2, j] * box1_size[2]
        )
        sep = wp.abs(pos12[j]) - box2_size[j] - radius1
        if sep > septol:
            return 0, contact_dist, contact_pos, contact_normal
        if sep > sep_best:
            sep_best = sep
            code = 3 + j

    sep_face = sep_best
    code_face = code

    # edge-cross axes: candidate direction is axis i of box1 crossed with axis j of box2
    for i in range(3):
        for j in range(3):
            # cross product of e_i with column j of rot, in box1 frame; component i is zero
            i1 = (i + 1) % 3
            i2 = (i + 2) % 3
            ax1 = -rot[i2, j]
            ax2 = rot[i1, j]

            # the cross product of two unit vectors has norm sin(angle); for nearly parallel
            # edges the components above are pure cancellation noise and the direction is
            # meaningless, so require sin(angle) well above rounding; the skipped axes are
            # covered by the face normals, which the cross product converges to as the angle
            # vanishes
            norm2 = ax1 * ax1 + ax2 * ax2
            if norm2 < _BOXBOX_PAREPS:
                continue
            inv = 1.0 / wp.sqrt(norm2)
            ax1 = ax1 * inv
            ax2 = ax2 * inv

            # support radius of box1: component i of axis is zero by construction
            radius1 = box1_size[i1] * wp.abs(ax1) + box1_size[i2] * wp.abs(ax2)

            # support radius of box2: transform axis to box2 frame; component j is zero there,
            # and only components i1, i2 of the axis are nonzero here
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            a2_1 = ax1 * rot[i1, j1] + ax2 * rot[i2, j1]
            a2_2 = ax1 * rot[i1, j2] + ax2 * rot[i2, j2]
            radius2 = box2_size[j1] * wp.abs(a2_1) + box2_size[j2] * wp.abs(a2_2)

            sep = wp.abs(ax1 * pos21[i1] + ax2 * pos21[i2]) - radius1 - radius2
            if sep > septol:
                return 0, contact_dist, contact_pos, contact_normal

            # an edge axis must beat the best face axis by a bias-scaled amount: on exact ties
            # the face manifold (multiple points) is strictly better for the solver
            if sep - _BOXBOX_EDGEBIAS * wp.abs(sep) > sep_best and sep > sep_face:
                sep_best = sep
                code = 6 + 3 * i + j

    if code < 0:
        return (
            0,
            contact_dist,
            contact_pos,
            contact_normal,
        )  # cannot happen: some face axis always sets code

    # winning edge pair (edge_i, edge_j) and its unit separating axis in box1 frame, set below
    # if an edge axis wins
    edge_i = int(0)
    edge_j = int(0)
    i1 = int(0)
    i2 = int(0)
    axis = wp.vec3(0.0)

    # a winning edge axis nearly parallel to the best face axis (within ~8 degrees)
    # duplicates it: the face manifold covers the same contact with multiple points, and
    # resting stacks flip between the two codes by rounding noise if the near-tie is
    # allowed to alternate. The face is substituted unless the edge is better by five
    # percent of the face depth. Substituting after the search, rather than filtering during
    # it, prevents a worse non-aliasing edge from stealing the contact that the substitution
    # meant to give to the face.
    if code >= 6:
        edge_i = (code - 6) // 3
        edge_j = (code - 6) % 3
        i1 = (edge_i + 1) % 3
        i2 = (edge_i + 2) % 3
        axis[i1] = -rot[i2, edge_j]
        axis[i2] = rot[i1, edge_j]
        # the edge-axis norm is bounded below by sqrt(_BOXBOX_PAREPS)
        axis = wp.normalize(axis)
        face_dot = float(0.0)
        if code_face < 3:
            face_dot = wp.abs(axis[code_face])
        else:
            f = code_face - 3
            face_dot = wp.abs(
                axis[0] * rot[0, f] + axis[1] * rot[1, f] + axis[2] * rot[2, f]
            )
        if face_dot > 0.99 and sep_best < sep_face + 0.05 * wp.abs(sep_face) + MINVAL:
            code = code_face
            sep_best = sep_face

    # ------------------------------ stage 2a: edge-edge contact

    if code >= 6:
        j1 = (edge_j + 1) % 3
        j2 = (edge_j + 2) % 3

        # orient the separating axis from box1 toward box2
        if wp.dot(axis, pos21) < 0.0:
            axis = -axis

        # supporting edges: the box1 edge runs along e_i at a corner selected by the axis
        # signs in (i1, i2); the box2 edge runs along column j at a corner selected by the
        # signs of the axis in box2 coordinates. A near-zero component makes the sign choice
        # meaningless -- both edges support the axis -- and rounding can pick the wrong one,
        # producing witness points on the wrong side of the box. Enumerate both signs for any
        # ambiguous component (at most one per box) and keep the closest witness pair.
        a2 = wp.vec3(
            axis[0] * rot[0, 0] + axis[1] * rot[1, 0] + axis[2] * rot[2, 0],
            axis[0] * rot[0, 1] + axis[1] * rot[1, 1] + axis[2] * rot[2, 1],
            axis[0] * rot[0, 2] + axis[1] * rot[1, 2] + axis[2] * rot[2, 2],
        )
        amb1 = int(-1)
        amb2 = int(-1)
        if wp.abs(axis[i1]) < _BOXBOX_SGNEPS:
            amb1 = i1
        elif wp.abs(axis[i2]) < _BOXBOX_SGNEPS:
            amb1 = i2
        if wp.abs(a2[j1]) < _BOXBOX_SGNEPS:
            amb2 = j1
        elif wp.abs(a2[j2]) < _BOXBOX_SGNEPS:
            amb2 = j2

        d2 = wp.vec3(rot[0, edge_j], rot[1, edge_j], rot[2, edge_j])
        b = d2[edge_i]  # d1 . d2, with d1 = e_i
        denom = 1.0 - b * b

        w1 = wp.vec3(0.0)
        w2 = wp.vec3(0.0)
        best_d2 = float(MAXVAL)
        for v1 in range(wp.where(amb1 >= 0, 2, 1)):
            for v2 in range(wp.where(amb2 >= 0, 2, 1)):
                # corner of the box1 edge: support along +axis, ambiguous component flipped by v1
                c1 = wp.vec3(0.0)
                c1[i1] = wp.where(axis[i1] >= 0.0, box1_size[i1], -box1_size[i1])
                c1[i2] = wp.where(axis[i2] >= 0.0, box1_size[i2], -box1_size[i2])
                if amb1 >= 0 and v1 != 0:
                    c1[amb1] = -c1[amb1]

                # corner of the box2 edge: support along -axis in box2 coordinates
                cc = wp.vec3(0.0)
                cc[j1] = wp.where(a2[j1] >= 0.0, -box2_size[j1], box2_size[j1])
                cc[j2] = wp.where(a2[j2] >= 0.0, -box2_size[j2], box2_size[j2])
                if amb2 >= 0 and v2 != 0:
                    cc[amb2] = -cc[amb2]
                c2 = rot @ cc + pos21

                # closest points between the two edge segments (directions are unit vectors)
                e = c2 - c1
                d1e = e[edge_i]  # d1 . e
                d2e = wp.dot(d2, e)
                s = float(0.0)
                if denom >= MINVAL:
                    s = (d1e - b * d2e) / denom

                # clamp into the segments, letting each clamp re-solve the other parameter
                s = wp.clamp(s, -box1_size[edge_i], box1_size[edge_i])
                t = wp.clamp(b * s - d2e, -box2_size[edge_j], box2_size[edge_j])
                s = wp.clamp(d1e + b * t, -box1_size[edge_i], box1_size[edge_i])

                # c1[i] is zero, so the box1 witness is c1 with component i set to s
                p1 = c1
                p1[edge_i] = s
                p2 = c2 + d2 * t
                gap = p2 - p1
                gap2 = wp.dot(gap, gap)
                if gap2 < best_d2:
                    best_d2 = gap2
                    w1 = p1
                    w2 = p2

        # signed distance along the axis
        dist = wp.dot(w2 - w1, axis)
        if dist > septol:
            return 0, contact_dist, contact_pos, contact_normal

        # contact at the midpoint of the witness pair: for penetrating edges this is inside both
        # boxes; in the margin band it is midway between the two surfaces
        mid = 0.5 * (w1 + w2)

        contact_dist[0] = dist
        contact_pos[0] = box1_rot @ mid + box1_pos
        contact_normal = box1_rot @ axis
        return 1, contact_dist, contact_pos, contact_normal

    # ------------------------------ stage 2b: face contact

    # reference box: owner of the winning face; incident box: the other one
    ref1 = code < 3  # is box1 the reference?
    a = wp.where(ref1, code, code - 3)  # face axis of the reference box
    sizeref = wp.where(ref1, box1_size, box2_size)
    sizeinc = wp.where(ref1, box2_size, box1_size)
    posref = wp.where(ref1, box1_pos, box2_pos)
    matref = wp.where(ref1, box1_rot, box2_rot)
    posoi = wp.where(ref1, pos21, pos12)  # incident center in reference frame

    # incident box axes in reference frame: rot maps box2 to box1, transpose maps box1 to box2;
    # rinc[r, c] = component r of incident axis c, in reference frame
    rinc = wp.where(ref1, rot, wp.transpose(rot))

    # face direction: +1 if the incident box lies along +a, else -1
    sgn = wp.where(posoi[a] >= 0.0, 1.0, -1.0)

    # incident face: the face of the incident box most opposed to the reference face normal
    binc = int(0)
    for k in range(1, 3):
        if wp.abs(rinc[a, k]) > wp.abs(rinc[a, binc]):
            binc = k
    tinc = wp.where(
        sgn * rinc[a, binc] > 0.0, -1.0, 1.0
    )  # sign making the incident normal oppose

    # corners of the incident face in reference frame, cyclic winding; the in-plane
    # coordinates are (x, y) = the two non-a reference axes, z is the signed distance
    # above the reference face plane (negative = inside the reference box)
    ax = (a + 1) % 3
    ay = (a + 2) % 3
    bu = (binc + 1) % 3
    bv = (binc + 2) % 3

    # face center and in-face half-edge offsets, in the projected (x, y, z) coordinates
    coords = wp.vec3i(ax, ay, a)
    cx = wp.vec3(0.0)
    du = wp.vec3(0.0)
    dv = wp.vec3(0.0)
    for r in range(3):
        c = coords[r]
        cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[c, binc]
        du[r] = sizeinc[bu] * rinc[c, bu]
        dv[r] = sizeinc[bv] * rinc[c, bv]
    cx[2] = sgn * cx[2] - sizeref[a]
    du[2] = du[2] * sgn
    dv[2] = dv[2] * sgn

    # corner signs (su, sv): (1, 1), (-1, 1), (-1, -1), (1, -1)
    poly = mat83f()
    for k in range(4):
        su = wp.where(k == 0 or k == 3, 1.0, -1.0)
        sv = wp.where(k < 2, 1.0, -1.0)
        poly[k] = cx + su * du + sv * dv

    # clip against the four side planes of the reference face
    nvert = int(4)
    nvert, poly = _box_box_clip(nvert, poly, 0, 1.0, sizeref[ax])
    nvert, poly = _box_box_clip(nvert, poly, 0, -1.0, sizeref[ax])
    nvert, poly = _box_box_clip(nvert, poly, 1, 1.0, sizeref[ay])
    nvert, poly = _box_box_clip(nvert, poly, 1, -1.0, sizeref[ay])

    # accept vertices within the margin band, dropping near-duplicates produced by clipping
    # at polygon corners; duplicate radius is relative to the reference face scale; accepted
    # vertices are staged in contact_pos (reference-frame coordinates)
    naccept = int(0)
    dupe2 = _BOXBOX_DUPEPS * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay])
    for k in range(nvert):
        if poly[k, 2] > margin:
            continue
        dupe = bool(False)
        for q in range(naccept):
            dx = contact_pos[q, 0] - poly[k, 0]
            dy = contact_pos[q, 1] - poly[k, 1]
            if dx * dx + dy * dy < dupe2:
                dupe = True
                break
        if not dupe:
            contact_pos[naccept] = poly[k]
            naccept += 1

    if naccept == 0:
        return 0, contact_dist, contact_pos, contact_normal

    # world normal points from geom1 to geom2: along +sgn * a of the reference frame when box1
    # is the reference, opposite when box2 is
    nsign = wp.where(ref1, sgn, -sgn)
    contact_normal = nsign * wp.vec3(matref[0, a], matref[1, a], matref[2, a])

    for k in range(naccept):
        v = contact_pos[k]

        # contact position: on the clipped incident polygon in (x, y), midway between the
        # reference face plane and the incident surface along the face axis
        posc = wp.vec3(0.0)
        posc[ax] = v[0]
        posc[ay] = v[1]
        posc[a] = sgn * (sizeref[a] + 0.5 * v[2])

        contact_dist[k] = v[2]
        contact_pos[k] = matref @ posc + posref

    return naccept, contact_dist, contact_pos, contact_normal


@wp.func
def box_box_wrapper(
    # Data in:
    naconmax_in: int,
    # In:
    box1: Geom,
    box2: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: wp.vec2,
    solreffriction: wp.vec2,
    solimp: vec5,
    adhesion: float,
    geoms: wp.vec2i,
    pairid: wp.vec2i,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
):
    """Calculates contacts between two boxes."""
    # Call the core function to get contact geometry; as in rigid, the collider's acceptance
    # band is margin + gap
    ncon, dist, pos, normal = box_box(
        box1.pos,
        box1.rot,
        box1.size,
        box2.pos,
        box2.rot,
        box2.size,
        margin + gap,
    )
    if ncon == 0:
        return
    frame = contact_frame(normal)

    for i in range(ncon):
        write_contact(
            naconmax_in,
            i,
            dist[i],
            pos[i],
            frame,
            margin,
            gap,
            condim,
            friction,
            solref,
            solreffriction,
            solimp,
            adhesion,
            geoms,
            pairid,
            worldid,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            contact_adhesion_out,
            nacon_out,
        )
