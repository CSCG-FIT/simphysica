# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""EPA for rigid convex pairs (the rigid solver): seed and expand the polytope.

The initial polytope is built from the terminal GJK simplex; the expanding
face search, horizon maintenance and penetration witnesses follow. Both
witnesses are stored interleaved per Minkowski vertex. Face winding, packed
indices and partial writes on failed seeds are consumed by the multicontact
routines (``convex_manifold``); preserve that workspace ABI. Only ordinary
rigid convex pairs reach this stage; heightfields are rejected by rigid_step.
See LICENSE.MuJoCo-Warp for the ported numerical implementation.
"""

from typing import Tuple

import warp as wp

from .contact_math import MINVAL
from .rigid_gjk import (
    FLOAT_MAX,
    _det3,
    _discrete_geoms,
    _project_origin_plane,
    _supports_multiccd,
    support,
)
from .rigid_types import Geom, GJKResult, OverflowType, Polytope, mat43

# Minimal interior distance of the polytope to the origin, and EPA tolerance.
MIN_DIST2 = 1e-10
MIN_DIST3 = 1e-10
MIN_DIST4 = 1e-17
MIN_EPATOL = 1e-7


@wp.func
def _attach_face(pt: Polytope, idx: int, v1: int, v2: int, v3: int) -> float:
    # out of memory, returning 0 will force EPA to return early without contact
    if pt.nface == pt.face.shape[0]:
        return 0.0

    # compute witness point v
    p1 = pt.vert[2 * v1] - pt.vert[2 * v1 + 1]
    p2 = pt.vert[2 * v2] - pt.vert[2 * v2 + 1]
    p3 = pt.vert[2 * v3] - pt.vert[2 * v3 + 1]
    r, ret = _project_origin_plane(p3, p2, p1)
    if ret:
        return 0.0

    # ensure projection points outward from the polytope
    if wp.dot(r, p1 - pt.center) < 0.0:
        r = -r

    face = v1 + (v2 << 10) + (v3 << 20)
    pt.face[idx] = face
    pt.face_pr[idx] = r

    pt.face_norm2[idx] = wp.dot(r, r)
    return pt.face_norm2[idx]


@wp.func
def _epa_support(
    pt: Polytope,
    idx: int,
    geom1: Geom,
    geom2: Geom,
    geom1_type: int,
    geom2_type: int,
    dir: wp.vec3,
) -> Tuple[int, int]:
    sp = support(geom1, geom1_type, dir)
    pt.vert[2 * idx] = sp.point
    pt.vert_index[2 * idx] = sp.vertex_index
    index1 = sp.cached_index

    sp = support(geom2, geom2_type, -dir)
    pt.vert[2 * idx + 1] = sp.point
    pt.vert_index[2 * idx + 1] = sp.vertex_index
    index2 = sp.cached_index

    return index1, index2


@wp.func
def _same_side(p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, p3: wp.vec3) -> bool:
    n = wp.cross(p1 - p0, p2 - p0)
    dot1 = wp.dot(n, p3 - p0)
    dot2 = wp.dot(n, -p0)
    return (dot1 > 0.0 and dot2 > 0.0) or (dot1 < 0.0 and dot2 < 0.0)


@wp.func
def _test_tetra(p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, p3: wp.vec3) -> bool:
    return (
        _same_side(p0, p1, p2, p3)
        and _same_side(p1, p2, p3, p0)
        and _same_side(p2, p3, p0, p1)
        and _same_side(p3, p0, p1, p2)
    )


@wp.func
def _tri_affine_coord(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3, p: wp.vec3) -> wp.vec3:
    # compute minors as in S2D
    M_14 = (
        v2[1] * v3[2]
        - v2[2] * v3[1]
        - v1[1] * v3[2]
        + v1[2] * v3[1]
        + v1[1] * v2[2]
        - v1[2] * v2[1]
    )
    M_24 = (
        v2[0] * v3[2]
        - v2[2] * v3[0]
        - v1[0] * v3[2]
        + v1[2] * v3[0]
        + v1[0] * v2[2]
        - v1[2] * v2[0]
    )
    M_34 = (
        v2[0] * v3[1]
        - v2[1] * v3[0]
        - v1[0] * v3[1]
        + v1[1] * v3[0]
        + v1[0] * v2[1]
        - v1[1] * v2[0]
    )

    # exclude one of the axes with the largest projection
    # of the simplex using the computed minors
    M_max = 0.0
    x = 0
    y = 0

    mu1 = wp.abs(M_14)
    mu2 = wp.abs(M_24)
    mu3 = wp.abs(M_34)

    if mu1 >= mu2 and mu1 >= mu3:
        M_max = M_14
        x = 1
        y = 2
    elif mu2 >= mu3:
        M_max = M_24
        x = 0
        y = 2
    else:
        M_max = M_34
        x = 0
        y = 1

    # C31 corresponds to the signed area of 2-simplex: (v, s2, s3)
    C31 = (
        p[x] * v2[y]
        + p[y] * v3[x]
        + v2[x] * v3[y]
        - p[x] * v3[y]
        - p[y] * v2[x]
        - v3[x] * v2[y]
    )

    # C32 corresponds to the signed area of 2-simplex: (v, s1, s3)
    C32 = (
        p[x] * v3[y]
        + p[y] * v1[x]
        + v3[x] * v1[y]
        - p[x] * v1[y]
        - p[y] * v3[x]
        - v1[x] * v3[y]
    )

    # C33 corresponds to the signed area of 2-simplex: (v, s1, s2)
    C33 = (
        p[x] * v1[y]
        + p[y] * v2[x]
        + v1[x] * v2[y]
        - p[x] * v2[y]
        - p[y] * v1[x]
        - v2[x] * v1[y]
    )

    # compute affine coordinates
    return wp.vec3(C31 / M_max, C32 / M_max, C33 / M_max)


@wp.func
def _tri_point_intersect(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3, p: wp.vec3) -> bool:
    coordinates = _tri_affine_coord(v1, v2, v3, p)
    l1 = coordinates[0]
    l2 = coordinates[1]
    l3 = coordinates[2]

    if l1 < 0.0 or l2 < 0.0 or l3 < 0.0:
        return False

    pr = wp.vec3()
    pr[0] = v1[0] * l1 + v2[0] * l2 + v3[0] * l3
    pr[1] = v1[1] * l1 + v2[1] * l2 + v3[1] * l3
    pr[2] = v1[2] * l1 + v2[2] * l2 + v3[2] * l3
    return wp.norm_l2(pr - p) < MINVAL


@wp.func
def _replace_simplex3(pt: Polytope, v1: int, v2: int, v3: int) -> GJKResult:
    result = GJKResult()

    # reset GJK simplex
    simplex1 = mat43()
    simplex1[0] = pt.vert[2 * v1]
    simplex1[1] = pt.vert[2 * v2]
    simplex1[2] = pt.vert[2 * v3]

    simplex2 = mat43()
    simplex2[0] = pt.vert[2 * v1 + 1]
    simplex2[1] = pt.vert[2 * v2 + 1]
    simplex2[2] = pt.vert[2 * v3 + 1]

    simplex = mat43()
    simplex[0] = simplex1[0] - simplex2[0]
    simplex[1] = simplex1[1] - simplex2[1]
    simplex[2] = simplex1[2] - simplex2[2]

    simplex_index1 = wp.vec4i()
    simplex_index1[0] = pt.vert_index[2 * v1]
    simplex_index1[1] = pt.vert_index[2 * v2]
    simplex_index1[2] = pt.vert_index[2 * v3]

    simplex_index2 = wp.vec4i()
    simplex_index2[0] = pt.vert_index[2 * v1 + 1]
    simplex_index2[1] = pt.vert_index[2 * v2 + 1]
    simplex_index2[2] = pt.vert_index[2 * v3 + 1]

    result.simplex = simplex
    result.simplex1 = simplex1
    result.simplex2 = simplex2
    result.simplex_index1 = simplex_index1
    result.simplex_index2 = simplex_index2

    return result


@wp.func
def _rotmat(axis: wp.vec3) -> wp.mat33:
    n = wp.norm_l2(axis)
    u1 = axis[0] / n
    u2 = axis[1] / n
    u3 = axis[2] / n

    sin = 0.86602540378  # sin(120 deg)
    cos = -0.5  # cos(120 deg)
    R = wp.mat33()
    R[0, 0] = cos + u1 * u1 * (1.0 - cos)
    R[0, 1] = u1 * u2 * (1.0 - cos) - u3 * sin
    R[0, 2] = u1 * u3 * (1.0 - cos) + u2 * sin
    R[1, 0] = u2 * u1 * (1.0 - cos) + u3 * sin
    R[1, 1] = cos + u2 * u2 * (1.0 - cos)
    R[1, 2] = u2 * u3 * (1.0 - cos) - u1 * sin
    R[2, 0] = u1 * u3 * (1.0 - cos) - u2 * sin
    R[2, 1] = u2 * u3 * (1.0 - cos) + u1 * sin
    R[2, 2] = cos + u3 * u3 * (1.0 - cos)
    return R


@wp.func
def _ray_triangle(
    v1: wp.vec3, v2: wp.vec3, v3: wp.vec3, v4: wp.vec3, v5: wp.vec3
) -> int:
    vol1 = _det3(v3 - v1, v4 - v1, v2 - v1)
    vol2 = _det3(v4 - v1, v5 - v1, v2 - v1)
    vol3 = _det3(v5 - v1, v3 - v1, v2 - v1)

    if vol1 >= 0.0 and vol2 >= 0.0 and vol3 >= 0.0:
        return 1
    if vol1 <= 0.0 and vol2 <= 0.0 and vol3 <= 0.0:
        return -1
    return 0


@wp.func
def _polytope2(
    # In:
    pt: Polytope,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    simplex_index1: wp.vec4i,
    simplex_index2: wp.vec4i,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
) -> Tuple[Polytope, GJKResult]:
    """Create polytope for EPA given a 1-simplex from GJK."""
    diff = simplex[1] - simplex[0]

    # set the polytope center
    pt.center = 0.5 * (simplex[0] + simplex[1])

    # find component with smallest magnitude (so cross product is largest)
    value = FLOAT_MAX
    index = 0
    for i in range(3):
        if wp.abs(diff[i]) < value:
            value = wp.abs(diff[i])
            index = i

    # cross product with best coordinate axis
    e = wp.vec3(0.0, 0.0, 0.0)
    e[index] = 1.0
    d1 = wp.cross(e, diff)

    # rotate around the line segment to get three more points spaced 120 degrees apart
    R = _rotmat(diff)
    d2 = R @ d1
    d3 = R @ d2

    # save vertices and get indices for each one
    pt.vert[0] = simplex1[0]
    pt.vert[1] = simplex2[0]
    pt.vert[2] = simplex1[1]
    pt.vert[3] = simplex2[1]

    pt.vert_index[0] = simplex_index1[0]
    pt.vert_index[1] = simplex_index2[0]
    pt.vert_index[2] = simplex_index1[1]
    pt.vert_index[3] = simplex_index2[1]

    _epa_support(pt, 2, geom1, geom2, geomtype1, geomtype2, d1 / wp.norm_l2(d1))
    _epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, d2 / wp.norm_l2(d2))
    _epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, d3 / wp.norm_l2(d3))

    # build hexahedron
    if _attach_face(pt, 0, 0, 2, 3) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 2, 3)

    if _attach_face(pt, 1, 0, 4, 2) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 4, 2)

    if _attach_face(pt, 2, 0, 3, 4) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 3, 4)

    if _attach_face(pt, 3, 1, 3, 2) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 1, 3, 2)

    if _attach_face(pt, 4, 1, 2, 4) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 1, 2, 4)

    if _attach_face(pt, 5, 1, 4, 3) < MIN_DIST2:
        pt.status = -1
        return pt, _replace_simplex3(pt, 1, 4, 3)

    # check hexahedron is convex
    v2 = pt.vert[4] - pt.vert[5]
    v3 = pt.vert[6] - pt.vert[7]
    v4 = pt.vert[8] - pt.vert[9]
    if not _ray_triangle(simplex[0], simplex[1], v2, v3, v4):
        pt.status = 1
        return pt, GJKResult()

    # set polytope counts
    pt.nvert = 5
    pt.nface = 6
    pt.status = 0
    return pt, GJKResult()


@wp.func
def _polytope3(
    # In:
    pt: Polytope,
    dist: float,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    simplex_index1: wp.vec4i,
    simplex_index2: wp.vec4i,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
) -> Polytope:
    """Create polytope for EPA given a 2-simplex from GJK."""
    # set the polytope center
    pt.center = (simplex[0] + simplex[1] + simplex[2]) * wp.static(1.0 / 3.0)

    # get normals in both directions
    n = wp.cross(simplex[1] - simplex[0], simplex[2] - simplex[0])
    norm = wp.norm_l2(n)
    if norm < MINVAL:
        pt.status = 2
        return pt
    n = n / norm

    pt.vert[0] = simplex1[0]
    pt.vert[1] = simplex2[0]
    pt.vert[2] = simplex1[1]
    pt.vert[3] = simplex2[1]
    pt.vert[4] = simplex1[2]
    pt.vert[5] = simplex2[2]

    pt.vert_index[0] = simplex_index1[0]
    pt.vert_index[1] = simplex_index2[0]
    pt.vert_index[2] = simplex_index1[1]
    pt.vert_index[3] = simplex_index2[1]
    pt.vert_index[4] = simplex_index1[2]
    pt.vert_index[5] = simplex_index2[2]

    _epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, -n)
    _epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, n)

    v1 = simplex[0]
    v2 = simplex[1]
    v3 = simplex[2]
    v4 = pt.vert[6] - pt.vert[7]
    v5 = pt.vert[8] - pt.vert[9]

    # check that v4 is not contained in the 2-simplex
    if _tri_point_intersect(v1, v2, v3, v4):
        pt.status = 3
        return pt

    # check that v5 is not contained in the 2-simplex
    if _tri_point_intersect(v1, v2, v3, v5):
        pt.status = 4
        return pt

    # if origin does not lie on simplex then we need to check that the hexahedron contains the
    # origin
    if (
        dist > 1e-5
        and not _test_tetra(v1, v2, v3, v4)
        and not _test_tetra(v1, v2, v3, v5)
    ):
        pt.status = 5
        return pt

    # create hexahedron for EPA
    if _attach_face(pt, 0, 4, 0, 1) < MIN_DIST3:
        pt.status = 6
        return pt
    if _attach_face(pt, 1, 4, 2, 0) < MIN_DIST3:
        pt.status = 7
        return pt
    if _attach_face(pt, 2, 4, 1, 2) < MIN_DIST3:
        pt.status = 8
        return pt
    if _attach_face(pt, 3, 3, 1, 0) < MIN_DIST3:
        pt.status = 9
        return pt
    if _attach_face(pt, 4, 3, 0, 2) < MIN_DIST3:
        pt.status = 10
        return pt
    if _attach_face(pt, 5, 3, 2, 1) < MIN_DIST3:
        pt.status = 11
        return pt

    # set polytope counts
    pt.nvert = 5
    pt.nface = 6
    pt.status = 0
    return pt


@wp.func
def _polytope4(
    # In:
    pt: Polytope,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    simplex_index1: wp.vec4i,
    simplex_index2: wp.vec4i,
) -> Tuple[Polytope, GJKResult]:
    """Create polytope for EPA given a 3-simplex from GJK."""
    # set the polytope center
    pt.center = 0.25 * (simplex[0] + simplex[1] + simplex[2] + simplex[3])

    pt.vert[0] = simplex1[0]
    pt.vert[1] = simplex2[0]
    pt.vert[2] = simplex1[1]
    pt.vert[3] = simplex2[1]
    pt.vert[4] = simplex1[2]
    pt.vert[5] = simplex2[2]
    pt.vert[6] = simplex1[3]
    pt.vert[7] = simplex2[3]

    pt.vert_index[0] = simplex_index1[0]
    pt.vert_index[1] = simplex_index2[0]
    pt.vert_index[2] = simplex_index1[1]
    pt.vert_index[3] = simplex_index2[1]
    pt.vert_index[4] = simplex_index1[2]
    pt.vert_index[5] = simplex_index2[2]
    pt.vert_index[6] = simplex_index1[3]
    pt.vert_index[7] = simplex_index2[3]

    dist = wp.vec4()
    idx = int(0)

    # if the origin is on a face, replace the 3-simplex with a 2-simplex
    dist[0] = _attach_face(pt, 0, 0, 1, 2)
    if dist[0] < MIN_DIST4:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 1, 2)

    dist[1] = _attach_face(pt, 1, 0, 3, 1)
    if dist[1] < MIN_DIST4:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 3, 1)
    idx = wp.where(dist[0] < dist[1], 0, 1)

    dist[2] = _attach_face(pt, 2, 0, 2, 3)
    if dist[2] < MIN_DIST4:
        pt.status = -1
        return pt, _replace_simplex3(pt, 0, 2, 3)
    idx = wp.where(dist[2] < dist[idx], 2, idx)

    dist[3] = _attach_face(pt, 3, 3, 2, 1)
    if dist[3] < MIN_DIST4:
        pt.status = -1
        return pt, _replace_simplex3(pt, 3, 2, 1)
    idx = wp.where(dist[3] < dist[idx], 3, idx)

    if not _test_tetra(simplex[0], simplex[1], simplex[2], simplex[3]):
        if dist[idx] > MINVAL:
            pt.status = 12
            return pt, GJKResult()

        # fallback to closest face
        pt.status = -1
        if idx == 0:
            return pt, _replace_simplex3(pt, 0, 1, 2)
        elif idx == 1:
            return pt, _replace_simplex3(pt, 0, 3, 1)
        elif idx == 2:
            return pt, _replace_simplex3(pt, 0, 2, 3)
        else:
            return pt, _replace_simplex3(pt, 3, 2, 1)

    # set polytope counts
    pt.nvert = 4
    pt.nface = 4
    pt.status = 0
    return pt, GJKResult()


@wp.func
def _gjk_simplex_to_epa(
    # In:
    result: GJKResult,
    # Out:
    vert_out: wp.array[wp.vec3],
    vert_index_out: wp.array[int],
    face_out: wp.array[int],
) -> int:
    i2 = wp.where(result.dim > 1, 1, 0)
    i3 = wp.where(result.dim > 2, 2, 0)
    vert_out[0] = result.simplex1[0]
    vert_out[1] = result.simplex2[0]
    vert_out[2] = result.simplex1[i2]
    vert_out[3] = result.simplex2[i2]
    vert_out[4] = result.simplex1[i3]
    vert_out[5] = result.simplex2[i3]
    vert_index_out[0] = result.simplex_index1[0]
    vert_index_out[1] = result.simplex_index2[0]
    vert_index_out[2] = result.simplex_index1[i2]
    vert_index_out[3] = result.simplex_index2[i2]
    vert_index_out[4] = result.simplex_index1[i3]
    vert_index_out[5] = result.simplex_index2[i3]
    face_out[0] = 0 + (1 << 10) + (2 << 20)
    return 0


# Packed face flags share the 32-bit word with three 10-bit vertex indices.
_FACE_DELETED_BIT = wp.constant(wp.uint32(0x80000000))
_FACE_INVALID_BIT = wp.constant(wp.uint32(0x40000000))
_FACE_INVALID_OR_DELETED_MASK = wp.constant(wp.uint32(0xC0000000))


@wp.func
def _get_face_verts(face: int) -> wp.vec3i:
    """Return the three vertices of the face given by indices into the polytope vertex array."""
    return wp.vec3i(face & 0x3FF, (face >> 10) & 0x3FF, (face >> 20) & 0x3FF)


@wp.func
def _delete_face(face: int) -> int:
    """Return the face with the deleted bit enabled."""
    return int(wp.uint32(face) | _FACE_DELETED_BIT)


@wp.func
def _is_face_deleted(face: int) -> bool:
    """Return true if face is deleted."""
    return bool(wp.uint32(face) & _FACE_DELETED_BIT)


@wp.func
def _invalidate_face(face: int) -> int:
    """Return the face with the invalid bit enabled."""
    return int(wp.uint32(face) | _FACE_INVALID_BIT)


@wp.func
def _is_invalid_face(face: int) -> bool:
    """Return true if face is invalid or deleted."""
    return bool(wp.uint32(face) & _FACE_INVALID_OR_DELETED_MASK)


@wp.func
def _get_edge(edge: int) -> wp.vec2i:
    return wp.vec2i(edge & 0x3FF, (edge >> 10) & 0x3FF)


@wp.func
def _add_edge(pt: Polytope, e1: int, e2: int) -> int:
    n = pt.nhorizon

    if n < 0:
        return -1

    edge = (wp.min(e1, e2) << 10) | wp.max(e1, e2)

    for i in range(n):
        if edge == pt.horizon[i]:
            pt.horizon[i] = pt.horizon[n - 1]
            return n - 1

    # out of memory, force EPA to return early without contact
    if n == pt.horizon.shape[0]:
        return -1

    pt.horizon[n] = edge
    return n + 1


@wp.func
def _epa_witness(pt: Polytope, face_idx: int) -> Tuple[wp.vec3, wp.vec3, float]:
    face = _get_face_verts(pt.face[face_idx])
    # compute affine coordinates for witness points on plane defined by face
    v1 = pt.vert[2 * face[0]] - pt.vert[2 * face[0] + 1]
    v2 = pt.vert[2 * face[1]] - pt.vert[2 * face[1] + 1]
    v3 = pt.vert[2 * face[2]] - pt.vert[2 * face[2] + 1]

    coordinates = _tri_affine_coord(v1, v2, v3, pt.face_pr[face_idx])
    l1 = coordinates[0]
    l2 = coordinates[1]
    l3 = coordinates[2]

    # face on geom 2
    v1 = pt.vert[2 * face[0] + 1]
    v2 = pt.vert[2 * face[1] + 1]
    v3 = pt.vert[2 * face[2] + 1]
    x2 = wp.vec3()
    x2[0] = v1[0] * l1 + v2[0] * l2 + v3[0] * l3
    x2[1] = v1[1] * l1 + v2[1] * l2 + v3[1] * l3
    x2[2] = v1[2] * l1 + v2[2] * l2 + v3[2] * l3

    # face on geom 1
    v1 = pt.vert[2 * face[0]]
    v2 = pt.vert[2 * face[1]]
    v3 = pt.vert[2 * face[2]]
    x1 = wp.vec3()
    x1[0] = v1[0] * l1 + v2[0] * l2 + v3[0] * l3
    x1[1] = v1[1] * l1 + v2[1] * l2 + v3[1] * l3
    x1[2] = v1[2] * l1 + v2[2] * l2 + v3[2] * l3

    return x1, x2, -wp.sqrt(pt.face_norm2[face_idx])


@wp.func
def _epa(
    # In:
    tolerance: float,
    epa_iterations: int,
    pt: Polytope,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    is_discrete: bool,
    warn_overflow: bool,
    worldid: int,
    # Data out:
    overflow_out: wp.array[int],
) -> Tuple[float, wp.vec3, wp.vec3, int]:
    """Recover penetration data from two geoms in contact given an initial polytope."""
    upper = FLOAT_MAX
    upper2 = FLOAT_MAX
    idx = int(-1)
    pidx = int(-1)
    epsilon = wp.where(is_discrete, MIN_EPATOL, tolerance)
    nvalid = pt.nface  # number of potential faces for expanding the polytope

    # the face vertices are encoded in 10-bits that index the vertex array,
    # so iterations must be cap to limit the number of generated vertices
    # (one new vertex per iteration)
    epa_iterations = wp.min(epa_iterations, 1000)
    for _ in range(epa_iterations):
        pidx = idx
        idx = int(-1)
        lower2 = float(FLOAT_MAX)

        # find the face closest to the origin (lower bound for penetration depth)
        for i in range(pt.nface):
            if not _is_invalid_face(pt.face[i]) and pt.face_norm2[i] < lower2:
                idx = i
                lower2 = pt.face_norm2[i]

        # face not valid, return previous face
        if lower2 > upper2 or idx < 0:
            idx = pidx
            break

        # check if lower bound is 0
        if lower2 <= 0.0:
            break

        # compute support point w from the closest face's normal
        lower = wp.sqrt(lower2)
        wi = pt.nvert
        face_pr = pt.face_pr[idx]
        i1, i2 = _epa_support(
            pt, wi, geom1, geom2, geomtype1, geomtype2, face_pr / lower
        )
        w = pt.vert[2 * wi] - pt.vert[2 * wi + 1]
        geom1.index = i1
        geom2.index = i2
        pt.nvert += 1

        # upper bound for kth iteration (dot product before normalizing for better precision)
        upper_k = wp.dot(face_pr, w) / lower
        if upper_k < upper:
            upper = upper_k
            upper2 = upper * upper

        if upper - lower < epsilon:
            break

        # check if vertex wi is a repeated support point
        if is_discrete:
            found_repeated = bool(False)
            for i in range(pt.nvert - 1):
                if (
                    pt.vert_index[2 * i] == pt.vert_index[2 * wi]
                    and pt.vert_index[2 * i + 1] == pt.vert_index[2 * wi + 1]
                ):
                    found_repeated = True
                    break
            if found_repeated:
                break

        nvalid -= 1
        pt.face[idx] = _delete_face(pt.face[idx])
        face = _get_face_verts(pt.face[idx])
        pt.nhorizon = _add_edge(pt, face[0], face[1])
        pt.nhorizon = _add_edge(pt, face[1], face[2])
        pt.nhorizon = _add_edge(pt, face[2], face[0])
        if pt.nhorizon == -1:
            if warn_overflow:
                wp.printf(
                    "Warning: EPA horizon = %d isn't large enough.\n"
                    "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.EPA_HORIZON (or = 0 for all)\n",
                    pt.horizon.shape[0],
                )
            wp.atomic_or(overflow_out, worldid, OverflowType.EPA_HORIZON)
            idx = -1
            break

        # compute horizon for w
        for i in range(pt.nface):
            if _is_face_deleted(pt.face[i]):
                continue

            if wp.dot(pt.face_pr[i], w) - pt.face_norm2[i] > 1e-10:
                nvalid = wp.where(_is_invalid_face(pt.face[i]), nvalid, nvalid - 1)
                pt.face[i] = _delete_face(pt.face[i])
                face = _get_face_verts(pt.face[i])
                pt.nhorizon = _add_edge(pt, face[0], face[1])
                pt.nhorizon = _add_edge(pt, face[1], face[2])
                pt.nhorizon = _add_edge(pt, face[2], face[0])
                if pt.nhorizon == -1:
                    if warn_overflow:
                        wp.printf(
                            "Warning: EPA horizon = %d isn't large enough.\n"
                            "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.EPA_HORIZON (or = 0 for all)\n",
                            pt.horizon.shape[0],
                        )
                    wp.atomic_or(overflow_out, worldid, OverflowType.EPA_HORIZON)
                    idx = -1
                    break

        # insert w as new vertex and attach faces along the horizon
        for i in range(pt.nhorizon):
            edge = _get_edge(pt.horizon[i])
            dist2 = _attach_face(pt, pt.nface, wi, edge[0], edge[1])
            if dist2 == 0.0:
                idx = -1
                break

            pt.nface += 1

            if dist2 >= lower2 and dist2 <= upper2:
                nvalid += 1
            else:
                pt.face[pt.nface - 1] = _invalidate_face(pt.face[pt.nface - 1])

        # no face candidates left
        if nvalid == 0 or idx == -1:
            break

        # clear horizon
        pt.nhorizon = 0

    # return from valid face
    if idx > -1:
        x1, x2, dist = _epa_witness(pt, idx)
        return dist, x1, x2, idx
    return 0.0, wp.vec3(), wp.vec3(), -1


@wp.func
def epa_phase(
    # In:
    tolerance: float,
    epa_iterations: int,
    result: GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    vert: wp.array[wp.vec3],
    vert_index: wp.array[int],
    face: wp.array[int],
    face_pr: wp.array[wp.vec3],
    face_norm2: wp.array[float],
    horizon: wp.array[int],
    warn_overflow: bool,
    worldid: int,
    # Data out:
    overflow_out: wp.array[int],
) -> Tuple[float, int, wp.vec3, wp.vec3, int]:
    """Run EPA given GJK result. Returns (dist, ncontact, x1, x2, multiccd_idx)."""
    pt = Polytope()
    pt.nface = 0
    pt.nvert = 0
    pt.nhorizon = 0
    pt.vert = vert
    pt.vert_index = vert_index
    pt.face = face
    pt.face_pr = face_pr
    pt.face_norm2 = face_norm2
    pt.horizon = horizon

    if result.dim == 2:
        pt, new_result = _polytope2(
            pt,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
        )
        if pt.status == -1:
            result.simplex = new_result.simplex
            result.simplex1 = new_result.simplex1
            result.simplex2 = new_result.simplex2
            result.simplex_index1 = new_result.simplex_index1
            result.simplex_index2 = new_result.simplex_index2
            result.dim = 3
    elif result.dim == 4:
        pt, new_result = _polytope4(
            pt,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
        )
        if pt.status == -1:
            result.simplex = new_result.simplex
            result.simplex1 = new_result.simplex1
            result.simplex2 = new_result.simplex2
            result.simplex_index1 = new_result.simplex_index1
            result.simplex_index2 = new_result.simplex_index2
            result.dim = 3

    # polytope2 and polytope4 may need to fallback here
    if result.dim == 3:
        pt = _polytope3(
            pt,
            result.dist,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
        )

    # origin on boundary (objects are not considered penetrating)
    if pt.status:
        return result.dist, 1, result.x1, result.x2, -1

    is_discrete = _discrete_geoms(geomtype1, geomtype2) and (
        geom1.margin == 0.0 and geom2.margin == 0.0
    )
    dist, x1, x2, idx = _epa(
        tolerance,
        epa_iterations,
        pt,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        is_discrete,
        warn_overflow,
        worldid,
        overflow_out,
    )
    if idx == -1:
        return FLOAT_MAX, 0, wp.vec3(), wp.vec3(), -1

    if not _supports_multiccd(geom1, geom2, geomtype1, geomtype2):
        idx = -1

    return dist, 1, x1, x2, idx
