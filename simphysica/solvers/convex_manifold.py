# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Multi-contact witness reconstruction for native rigid convex pairs.

Ported from MuJoCo-Warp 3.17 collision_gjk (see LICENSE.MuJoCo-Warp).
The EPA face identifies features on both bodies. Align their faces or edges,
clip in the ordered reference polygon, then select up to four witness pairs.
The order of clipping, endpoint inclusion and strict area-improvement tests
is intentional: coincident witnesses in different slots remain separate.
Scratch arrays and the final contact writer belong to the CCD caller.
"""

import math
from typing import Tuple

import warp as wp

from .contact_math import MINVAL, safe_div
from .rigid_epa import _get_face_verts
from .rigid_gjk import FLOAT_MAX
from .rigid_types import Geom, GeomType, mat43, mat63

wp.set_module_options({"enable_backward": False})

FACE_TOL = wp.static(math.cos(0.0889))
EDGE_TOL = wp.static(math.sin(0.0889))
INTERSECT_TOL = 3e-7
_CYLINDER_COS_16 = tuple(math.cos(i * math.pi / 8.0) for i in range(16))
_CYLINDER_SIN_16 = tuple(math.sin(i * math.pi / 8.0) for i in range(16))


@wp.func
def _area4(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> float:
    """Computes area of a quadrilateral embedded in 3D space."""
    return 0.5 * wp.norm_l2(wp.cross(a - c, b - d))


@wp.func
def _polygon_quad(polygon: wp.array[wp.vec3], npolygon: int) -> wp.vec4i:
    """Returns the indices of a quadrilateral of maximum area in a convex polygon (npolygon > 4)."""
    b = int(1)
    c = int(2)
    d = int(3)
    res = wp.vec4i(0, b, c, d)
    m = _area4(polygon[0], polygon[b], polygon[c], polygon[d])
    for a in range(npolygon):
        while True:
            m_next = _area4(
                polygon[a], polygon[b], polygon[c], polygon[(d + 1) % npolygon]
            )
            if m_next <= m:
                break
            m = m_next
            d = (d + 1) % npolygon
            res = wp.vec4i(a, b, c, d)
            while True:
                m_next = _area4(
                    polygon[a], polygon[b], polygon[(c + 1) % npolygon], polygon[d]
                )
                if m_next <= m:
                    break
                m = m_next
                c = (c + 1) % npolygon
                res = wp.vec4i(a, b, c, d)
            while True:
                m_next = _area4(
                    polygon[a], polygon[(b + 1) % npolygon], polygon[c], polygon[d]
                )
                if m_next <= m:
                    break
                m = m_next
                b = (b + 1) % npolygon
                res = wp.vec4i(a, b, c, d)
        if b == a:
            b = (b + 1) % npolygon
            if c == b:
                c = (c + 1) % npolygon
                if d == c:
                    d = (d + 1) % npolygon
    return res


# return number (1, 2 or 3) of dimensions of a simplex; reorder vertices if necessary
@wp.func
def _feature_dim(
    face: wp.vec3i, vert_index: wp.array[int], vert: wp.array[wp.vec3], offset: int
) -> Tuple[int, wp.vec3i, wp.mat33]:
    v1i = vert_index[2 * face[0] + offset]
    v2i = vert_index[2 * face[1] + offset]
    v3i = vert_index[2 * face[2] + offset]

    feature_index = wp.vec3i(v1i, v2i, v3i)
    feature_vert = wp.mat33()
    feature_vert[0] = vert[2 * face[0] + offset]
    feature_vert[1] = vert[2 * face[1] + offset]
    feature_vert[2] = vert[2 * face[2] + offset]

    if v1i != v2i:
        dim = wp.where(v3i == v1i or v3i == v2i, 2, 3)
        return dim, feature_index, feature_vert

    feature_index[1] = v3i
    feature_vert[1] = vert[2 * face[2] + offset]

    dim = wp.where(v1i != v3i, 2, 1)
    return dim, feature_index, feature_vert


# find two normals that are facing each other within a tolerance, return 1 if found
@wp.func
def _aligned_faces(
    # In:
    vert1: wp.array[wp.vec3],
    len1: int,
    vert2: wp.array[wp.vec3],
    len2: int,
    dir: wp.vec3,
) -> Tuple[int, wp.vec2i]:
    res = wp.vec2i()
    dir_tol = EDGE_TOL * wp.norm_l2(dir)
    best = float(-FACE_TOL)
    found = int(0)
    for i in range(len1):
        if wp.dot(vert1[i], dir) >= -dir_tol:
            continue
        for j in range(len2):
            if wp.dot(vert2[j], dir) <= dir_tol:
                continue
            d = wp.dot(vert1[i], vert2[j])
            if d < best:
                best = d
                res[0] = i
                res[1] = j
                found = 1
    return found, res


# find two normals that are perpendicular to each other within a tolerance
# return 1 if found
@wp.func
def _aligned_face_edge(
    edge: wp.array[wp.vec3],
    nedge: int,
    face: wp.array[wp.vec3],
    nface: int,
    dir: wp.vec3,
) -> Tuple[int, wp.vec2i]:
    res = wp.vec2i()
    for i in range(nface):
        # ignore faces pointing away from the collision direction (negative dot product)
        if wp.dot(face[i], dir) <= MINVAL:
            continue

        for j in range(nedge):
            if wp.abs(wp.dot(edge[j], face[i])) < EDGE_TOL:
                res[0] = j
                res[1] = i
                return 1, res
    return 0, res


# find up to n <= 2 common integers of two arrays, return n
@wp.func
def _intersect1(
    a1: wp.array[int], a2: wp.array[int], start1: int, start2: int, len1: int, len2: int
) -> Tuple[int, wp.vec2i]:
    count = int(0)
    res = wp.vec2i()
    for i in range(start1, start1 + len1):
        for j in range(start2, start2 + len2):
            if a1[i] == a2[j]:
                res[count] = a1[i]
                count += 1
                if count == 2:
                    return 2, res
    return count, res


@wp.func
def _intersect2(
    a1: wp.vec2i, a2: wp.array[int], start2: int, len1: int, len2: int
) -> Tuple[int, wp.vec2i]:
    count = int(0)
    res = wp.vec2i()
    for i in range(len1):
        for j in range(start2, start2 + len2):
            if a1[i] == a2[j]:
                res[count] = a1[i]
                count += 1
                if count == 2:
                    return 2, res
    return count, res


# compute possible polygon normals of a mesh given up to 3 vertices
@wp.func
def _mesh_normals(
    # In:
    feature_dim: int,
    feature_index: wp.vec3i,
    mat: wp.mat33,
    vertadr: int,
    polyadr: int,
    polynormal: wp.array[wp.vec3],
    polymapadr: wp.array[int],
    polymapnum: wp.array[int],
    polymap: wp.array[int],
    # Out:
    normals_out: wp.array[wp.vec3],
    indices_out: wp.array[int],
) -> int:
    v1 = feature_index[0]
    v2 = feature_index[1]
    v3 = feature_index[2]
    if feature_dim == 3:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]

        v2_adr = polymapadr[vertadr + v2]
        v2_num = polymapnum[vertadr + v2]

        v3_adr = polymapadr[vertadr + v3]
        v3_num = polymapnum[vertadr + v3]

        faceset = wp.vec2i()
        n, edgeset = _intersect1(polymap, polymap, v1_adr, v2_adr, v1_num, v2_num)
        if n == 0:
            return 0
        n, faceset = _intersect2(edgeset, polymap, v3_adr, n, v3_num)
        if n == 0:
            return 0

        # three vertices on mesh define a unique face
        normals_out[0] = mat @ polynormal[polyadr + faceset[0]]
        indices_out[0] = faceset[0]
        return 1

    if feature_dim == 2:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]

        v2_adr = polymapadr[vertadr + v2]
        v2_num = polymapnum[vertadr + v2]

        # up to two faces as two vertices define an edge
        n, edgeset = _intersect1(polymap, polymap, v1_adr, v2_adr, v1_num, v2_num)
        if n == 0:
            return 0
        for i in range(n):
            normals_out[i] = mat @ polynormal[polyadr + edgeset[i]]
            indices_out[i] = edgeset[i]
        return n

    if feature_dim == 1:
        v1_adr = polymapadr[vertadr + v1]
        v1_num = polymapnum[vertadr + v1]
        for i in range(v1_num):
            index = polymap[v1_adr + i]
            normals_out[i] = mat @ polynormal[polyadr + index]
            indices_out[i] = index
        return v1_num
    return 0


# compute normal directional vectors along possible edges given by up to two vertices
@wp.func
def _mesh_edge_normals(
    # In:
    dim: int,
    mat: wp.mat33,
    pos: wp.vec3,
    vertadr: int,
    polyadr: int,
    vert: wp.array[wp.vec3],
    polyvertadr: wp.array[int],
    polyvertnum: wp.array[int],
    polyvert: wp.array[int],
    polymapadr: wp.array[int],
    polymapnum: wp.array[int],
    polymap: wp.array[int],
    v1i: int,
    v2i: int,
    # Out:
    normals_out: wp.array[wp.vec3],
    endverts_out: wp.array[wp.vec3],
) -> Tuple[int, wp.vec3]:
    v1 = mat @ vert[vertadr + v1i] + pos

    # only one edge
    if dim == 2:
        v2 = mat @ vert[vertadr + v2i] + pos
        endverts_out[0] = v2
        normals_out[0] = wp.normalize(v2 - v1)
        return 1, v1

    if dim == 1:
        v1_adr = polymapadr[vertadr + v1i]
        v1_num = polymapnum[vertadr + v1i]

        # loop through all faces with vertex v1
        for i in range(v1_num):
            idx = polymap[v1_adr + i]
            adr = polyvertadr[polyadr + idx]
            nvert = polyvertnum[polyadr + idx]
            # find previous vertex in polygon to form edge
            for j in range(nvert):
                if polyvert[adr + j] == v1i:
                    k = wp.where(j == 0, nvert - 1, j - 1)
                    endverts_out[i] = mat @ vert[vertadr + polyvert[adr + k]] + pos
                    normals_out[i] = wp.normalize(endverts_out[i] - v1)
        return v1_num, v1
    return 0, v1


# try recovering box normal from collision normal
@wp.func
def _box_normals2(
    # In:
    mat: wp.mat33,
    n: wp.vec3,
    # Out:
    normal_out: wp.array[wp.vec3],
    index_out: wp.array[int],
) -> int:
    # list of box face normals
    face_normals = mat63(
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -1.0,
    )

    # get local coordinates of the normal

    local_n = wp.normalize(
        wp.vec3(
            mat[0][0] * n[0] + mat[1][0] * n[1] + mat[2][0] * n[2],
            mat[0][1] * n[0] + mat[1][1] * n[1] + mat[2][1] * n[2],
            mat[0][2] * n[0] + mat[1][2] * n[1] + mat[2][2] * n[2],
        )
    )

    # determine if there is a side close to the normal
    for i in range(6):
        if wp.dot(local_n, face_normals[i]) > FACE_TOL:
            normal_out[0] = mat @ face_normals[i]
            index_out[0] = i
            return 1

    return 0


# compute possible face normals of a box given up to 3 vertices
@wp.func
def _box_normals(
    # In:
    feature_dim: int,
    feature_index: wp.vec3i,
    mat: wp.mat33,
    dir: wp.vec3,
    # Out:
    normal_out: wp.array[wp.vec3],
    index_out: wp.array[int],
) -> int:
    v1 = feature_index[0]
    v2 = feature_index[1]
    v3 = feature_index[2]

    if feature_dim == 3:
        c = 0
        x = float((v1 & 1) and (v2 & 1) and (v3 & 1)) - float(
            not (v1 & 1) and not (v2 & 1) and not (v3 & 1)
        )
        y = float((v1 & 2) and (v2 & 2) and (v3 & 2)) - float(
            not (v1 & 2) and not (v2 & 2) and not (v3 & 2)
        )
        z = float((v1 & 4) and (v2 & 4) and (v3 & 4)) - float(
            not (v1 & 4) and not (v2 & 4) and not (v3 & 4)
        )
        normal_out[0] = mat @ wp.vec3(x, y, z)
        sgn = x + y + z
        if x != 0.0:
            index_out[c] = 0
            c += 1
        if y != 0.0:
            index_out[c] = 2
            c += 1
        if z != 0.0:
            index_out[c] = 4
            c += 1
        if sgn == -1.0:
            index_out[0] = index_out[0] + 1
        if c == 1:
            return 1
        return _box_normals2(mat, dir, normal_out, index_out)
    if feature_dim == 2:
        c = 0
        x = float((v1 & 1) and (v2 & 1)) - float(not (v1 & 1) and not (v2 & 1))
        y = float((v1 & 2) and (v2 & 2)) - float(not (v1 & 2) and not (v2 & 2))
        z = float((v1 & 4) and (v2 & 4)) - float(not (v1 & 4) and not (v2 & 4))
        if x != 0.0:
            normal_out[c] = mat @ wp.vec3(x, 0.0, 0.0)
            index_out[c] = wp.where(x > 0.0, 0, 1)
            c += 1
        if y != 0.0:
            normal_out[c] = mat @ wp.vec3(0.0, y, 0.0)
            index_out[c] = wp.where(y > 0.0, 2, 3)
            c += 1
        if z != 0.0:
            normal_out[c] = mat @ wp.vec3(0.0, 0.0, z)
            index_out[c] = wp.where(z > 0.0, 4, 5)
            c += 1
        # c is 1 if edge is diagonal of a box face
        # c is 2 if edge is an external edge of box
        if c == 1 or c == 2:
            return c
        return _box_normals2(mat, dir, normal_out, index_out)

    if feature_dim == 1:
        x = wp.where(v1 & 1, 1.0, -1.0)
        y = wp.where(v1 & 2, 1.0, -1.0)
        z = wp.where(v1 & 4, 1.0, -1.0)
        normal_out[0] = mat @ wp.vec3(x, 0.0, 0.0)
        normal_out[1] = mat @ wp.vec3(0.0, y, 0.0)
        normal_out[2] = mat @ wp.vec3(0.0, 0.0, z)
        index_out[0] = wp.where(x > 0.0, 0, 1)
        index_out[1] = wp.where(y > 0.0, 2, 3)
        index_out[2] = wp.where(z > 0.0, 4, 5)
        return 3
    return 0


# compute possible edge normals for box for edge collisions
@wp.func
def _box_edge_normals(
    # In:
    dim: int,
    mat: wp.mat33,
    pos: wp.vec3,
    size: wp.vec3,
    v1i: int,
    v2i: int,
    # Out:
    normal_out: wp.array[wp.vec3],
    endvert_out: wp.array[wp.vec3],
) -> Tuple[int, wp.vec3]:
    x = wp.where(v1i & 1, size[0], -size[0])
    y = wp.where(v1i & 2, size[1], -size[1])
    z = wp.where(v1i & 4, size[2], -size[2])
    v1 = mat @ wp.vec3(x, y, z) + pos

    if dim == 2:
        x2 = wp.where(v2i & 1, size[0], -size[0])
        y2 = wp.where(v2i & 2, size[1], -size[1])
        z2 = wp.where(v2i & 4, size[2], -size[2])
        v2 = mat @ wp.vec3(x2, y2, z2) + pos
        endvert_out[0] = v2
        normal_out[0] = wp.normalize(v2 - v1)
        return 1, v1

    # return 3 adjacent vertices
    if dim == 1:
        endvert_out[0] = mat @ wp.vec3(-x, y, z) + pos
        normal_out[0] = wp.normalize(endvert_out[0] - v1)

        endvert_out[1] = mat @ wp.vec3(x, -y, z) + pos
        normal_out[1] = wp.normalize(endvert_out[1] - v1)

        endvert_out[2] = mat @ wp.vec3(x, y, -z) + pos
        normal_out[2] = wp.normalize(endvert_out[2] - v1)
        return 3, v1
    return 0, v1


# recover face of a box from its index
@wp.func
def _box_face(
    mat: wp.mat33, pos: wp.vec3, size: wp.vec3, idx: int, face_out: wp.array[wp.vec3]
) -> int:
    # compute global coordinates of the box face and face normal
    if idx == 0:  # right
        face_out[0] = mat @ wp.vec3(size[0], size[1], size[2]) + pos
        face_out[1] = mat @ wp.vec3(size[0], size[1], -size[2]) + pos
        face_out[2] = mat @ wp.vec3(size[0], -size[1], -size[2]) + pos
        face_out[3] = mat @ wp.vec3(size[0], -size[1], size[2]) + pos
        return 4
    if idx == 1:  # left
        face_out[0] = mat @ wp.vec3(-size[0], size[1], -size[2]) + pos
        face_out[1] = mat @ wp.vec3(-size[0], size[1], size[2]) + pos
        face_out[2] = mat @ wp.vec3(-size[0], -size[1], size[2]) + pos
        face_out[3] = mat @ wp.vec3(-size[0], -size[1], -size[2]) + pos
        return 4
    if idx == 2:  # top
        face_out[0] = mat @ wp.vec3(-size[0], size[1], -size[2]) + pos
        face_out[1] = mat @ wp.vec3(size[0], size[1], -size[2]) + pos
        face_out[2] = mat @ wp.vec3(size[0], size[1], size[2]) + pos
        face_out[3] = mat @ wp.vec3(-size[0], size[1], size[2]) + pos
        return 4
    if idx == 3:  # bottom
        face_out[0] = mat @ wp.vec3(-size[0], -size[1], size[2]) + pos
        face_out[1] = mat @ wp.vec3(size[0], -size[1], size[2]) + pos
        face_out[2] = mat @ wp.vec3(size[0], -size[1], -size[2]) + pos
        face_out[3] = mat @ wp.vec3(-size[0], -size[1], -size[2]) + pos
        return 4
    if idx == 4:  # front
        face_out[0] = mat @ wp.vec3(-size[0], size[1], size[2]) + pos
        face_out[1] = mat @ wp.vec3(size[0], size[1], size[2]) + pos
        face_out[2] = mat @ wp.vec3(size[0], -size[1], size[2]) + pos
        face_out[3] = mat @ wp.vec3(-size[0], -size[1], size[2]) + pos
        return 4
    if idx == 5:  # back
        face_out[0] = mat @ wp.vec3(size[0], size[1], -size[2]) + pos
        face_out[1] = mat @ wp.vec3(-size[0], size[1], -size[2]) + pos
        face_out[2] = mat @ wp.vec3(-size[0], -size[1], -size[2]) + pos
        face_out[3] = mat @ wp.vec3(size[0], -size[1], -size[2]) + pos
        return 4
    return 0


# recover mesh polygon from its index, return number of edges
@wp.func
def _mesh_face(
    # In:
    mat: wp.mat33,
    pos: wp.vec3,
    vertadr: int,
    polyadr: int,
    vert: wp.array[wp.vec3],
    polyvertadr: wp.array[int],
    polyvertnum: wp.array[int],
    polyvert: wp.array[int],
    idx: int,
    # Out:
    face_out: wp.array[wp.vec3],
) -> int:
    adr = polyvertadr[polyadr + idx]
    j = int(0)
    nvert = polyvertnum[polyadr + idx]
    for i in range(nvert - 1, -1, -1):
        v = vert[vertadr + polyvert[adr + i]]
        face_out[j] = mat @ v + pos
        j += 1
    return nvert


# try recovering the cylinder normal from vertex index
@wp.func
def _cylinder_normals(
    # In:
    feature_dim: int,
    feature_index: wp.vec3i,
    mat: wp.mat33,
    # Out:
    normal_out: wp.array[wp.vec3],
    index_out: wp.array[int],
) -> int:
    if feature_dim == 1:
        sgn = wp.where(feature_index[0] != 0, -1.0, 1.0)
        normal_out[0] = mat[:, 2] * sgn
        index_out[0] = feature_index[0]
        return 1
    return 0


# recover edge of a cylinder from collision point
@wp.func
def _cylinder_edge_normals(
    # In:
    dim: int,
    mat: wp.mat33,
    pos: wp.vec3,
    size: wp.vec3,
    margin: float,
    v: wp.vec3,
    v1i: int,
    # Out:
    normal_out: wp.array[wp.vec3],
    endvert_out: wp.array[wp.vec3],
) -> Tuple[int, wp.vec3]:
    if dim == 1 or dim == 2:
        sgn = wp.where(v1i != 0, 1.0, -1.0)
        # project margin-inflated vertex onto cylinder rim
        if margin > 0.0:
            diff = v - pos
            local0 = wp.dot(mat[:, 0], diff)
            local1 = wp.dot(mat[:, 1], diff)
            n2 = local0 * local0 + local1 * local1
            scl = wp.where(n2 >= MINVAL * MINVAL, safe_div(size[0], wp.sqrt(n2)), 0.0)
            v = mat @ wp.vec3(scl * local0, scl * local1, -sgn * size[1]) + pos
        res = mat[:, 2] * sgn
        normal_out[0] = res
        endvert_out[0] = v + res * (2.0 * size[1])
        return 1, v
    return 0, v


# recover face of a cylinder (approximated as a 16-gon) from its index
@wp.func
def _cylinder_face(
    # In:
    mat: wp.mat33,
    pos: wp.vec3,
    size: wp.vec3,
    idx: int,
    # Out:
    face_out: wp.array[wp.vec3],
) -> int:
    sgn = wp.where(idx != 0, -1.0, 1.0)
    center = mat[:, 2] * (sgn * size[1]) + pos
    col0 = mat[:, 0] * size[0]
    col1 = mat[:, 1] * (size[0] * sgn)
    face_out[0] = (
        col0 * wp.static(_CYLINDER_COS_16[0])
        - col1 * wp.static(_CYLINDER_SIN_16[0])
        + center
    )
    face_out[1] = (
        col0 * wp.static(_CYLINDER_COS_16[1])
        - col1 * wp.static(_CYLINDER_SIN_16[1])
        + center
    )
    face_out[2] = (
        col0 * wp.static(_CYLINDER_COS_16[2])
        - col1 * wp.static(_CYLINDER_SIN_16[2])
        + center
    )
    face_out[3] = (
        col0 * wp.static(_CYLINDER_COS_16[3])
        - col1 * wp.static(_CYLINDER_SIN_16[3])
        + center
    )
    face_out[4] = (
        col0 * wp.static(_CYLINDER_COS_16[4])
        - col1 * wp.static(_CYLINDER_SIN_16[4])
        + center
    )
    face_out[5] = (
        col0 * wp.static(_CYLINDER_COS_16[5])
        - col1 * wp.static(_CYLINDER_SIN_16[5])
        + center
    )
    face_out[6] = (
        col0 * wp.static(_CYLINDER_COS_16[6])
        - col1 * wp.static(_CYLINDER_SIN_16[6])
        + center
    )
    face_out[7] = (
        col0 * wp.static(_CYLINDER_COS_16[7])
        - col1 * wp.static(_CYLINDER_SIN_16[7])
        + center
    )
    face_out[8] = (
        col0 * wp.static(_CYLINDER_COS_16[8])
        - col1 * wp.static(_CYLINDER_SIN_16[8])
        + center
    )
    face_out[9] = (
        col0 * wp.static(_CYLINDER_COS_16[9])
        - col1 * wp.static(_CYLINDER_SIN_16[9])
        + center
    )
    face_out[10] = (
        col0 * wp.static(_CYLINDER_COS_16[10])
        - col1 * wp.static(_CYLINDER_SIN_16[10])
        + center
    )
    face_out[11] = (
        col0 * wp.static(_CYLINDER_COS_16[11])
        - col1 * wp.static(_CYLINDER_SIN_16[11])
        + center
    )
    face_out[12] = (
        col0 * wp.static(_CYLINDER_COS_16[12])
        - col1 * wp.static(_CYLINDER_SIN_16[12])
        + center
    )
    face_out[13] = (
        col0 * wp.static(_CYLINDER_COS_16[13])
        - col1 * wp.static(_CYLINDER_SIN_16[13])
        + center
    )
    face_out[14] = (
        col0 * wp.static(_CYLINDER_COS_16[14])
        - col1 * wp.static(_CYLINDER_SIN_16[14])
        + center
    )
    face_out[15] = (
        col0 * wp.static(_CYLINDER_COS_16[15])
        - col1 * wp.static(_CYLINDER_SIN_16[15])
        + center
    )
    return 16


# recover edge of a capsule from witness point
@wp.func
def _capsule_edge_normals(
    # In:
    mat: wp.mat33,
    pos: wp.vec3,
    size: wp.vec3,
    w: wp.vec3,
    # Out:
    normal_out: wp.array[wp.vec3],
    endvert_out: wp.array[wp.vec3],
) -> Tuple[int, wp.vec3]:
    res = mat[:, 2]
    pr = wp.dot(w - pos, res)
    length = size[1]
    normal_out[0] = res
    v = w + res * (-pr - length)
    endvert_out[0] = w + res * (-pr + length)
    return 1, v


@wp.func
def _plane_normal(v1: wp.vec3, v2: wp.vec3, n: wp.vec3) -> Tuple[float, wp.vec3]:
    v3 = v1 + n
    res = wp.cross(v2 - v1, v3 - v1)
    return wp.dot(res, v1), res


@wp.func
def _halfspace(a: wp.vec3, n: wp.vec3, p: wp.vec3) -> bool:
    return wp.dot(p - a, n) > -1e-10


@wp.func
def _plane_intersect(pn: wp.vec3, pd: float, a: wp.vec3, b: wp.vec3) -> float:
    """Returns the parameter t where the line a + t(b - a) intersects the given plane."""
    dot = wp.dot(pn, b - a)

    # parallel; no intersection
    if wp.abs(dot) < 1e-10:
        return FLOAT_MAX

    return (pd - wp.dot(pn, a)) / dot


@wp.func
def _witness_on_face(
    v: wp.vec3, p: wp.vec3, n: wp.vec3, dir: wp.vec3
) -> Tuple[wp.vec3, wp.vec3, float]:
    d = v - p
    w1 = v - wp.dot(d, n) * n
    dist = wp.dot(w1 - v, dir)
    w2 = w1 - dist * dir
    return w1, w2, dist


# clip a polygon against another polygon
@wp.func
def _polygon_clip(
    # In:
    plane_normal: wp.array[wp.vec3],
    plane_dist: wp.array[float],
    face1: wp.array[wp.vec3],
    nface1: int,
    face2: wp.array[wp.vec3],
    nface2: int,
    n: wp.vec3,
    dir: wp.vec3,
    margin: float,
    # Out:
    polygon_out: wp.array[wp.vec3],
    clipped_out: wp.array[wp.vec3],
) -> Tuple[int, mat43, mat43, wp.vec4]:
    witness1 = mat43()
    witness2 = mat43()
    dists = wp.vec4()

    # clipping face needs to be at least a triangle
    if nface1 < 3:
        return 0, witness1, witness2, dists

    # compute plane normal and distance to plane for each vertex
    pn = plane_normal
    pd = plane_dist
    for i in range(nface1 - 1):
        pdi, pni = _plane_normal(face1[i], face1[i + 1], n)
        pd[i] = pdi
        pn[i] = pni
    pdi, pni = _plane_normal(face1[nface1 - 1], face1[0], n)
    pd[nface1 - 1] = pdi
    pn[nface1 - 1] = pni

    # reserve 2 * max_sides as max sides for a clipped polygon
    npolygon = nface2
    nclipped = int(0)

    for i in range(nface2):
        polygon_out[i] = face2[i]

    # clip the polygon by one edge e at a time
    for e in range(nface1):
        for i in range(npolygon):
            # get edge PQ of the polygon
            P = polygon_out[i]
            Q = polygon_out[(i + 1) % npolygon]

            # determine if P and Q are in the halfspace of the clipping edge
            inside1 = _halfspace(face1[e], pn[e], P)
            inside2 = _halfspace(face1[e], pn[e], Q)

            # PQ entirely outside the clipping edge, skip
            if not inside1 and not inside2:
                continue

            # edge PQ is inside the clipping edge, add Q
            if inside1 and inside2:
                clipped_out[nclipped] = Q
                nclipped += 1
                continue

            # add new vertex to clipped polygon where PQ intersects the clipping edge
            t = _plane_intersect(pn[e], pd[e], P, Q)
            if t > -INTERSECT_TOL and t < 1.0 + INTERSECT_TOL:
                t = wp.clamp(t, 0.0, 1.0)
                clipped_out[nclipped] = P + t * (Q - P)
                nclipped += 1

            # add Q as PQ is now back inside the clipping edge
            if inside2:
                clipped_out[nclipped] = Q
                nclipped += 1

        # swap clipped and polygon
        tmp = polygon_out
        polygon_out = clipped_out
        clipped_out = tmp
        npolygon = nclipped
        nclipped = 0

    # prune out vertices with distance from the face exceeding margin
    m = int(npolygon)
    npolygon = int(0)
    for i in range(m):
        if wp.dot(polygon_out[i] - face1[0], n) <= margin:
            if npolygon != i:
                polygon_out[npolygon] = polygon_out[i]
            npolygon += 1

    if npolygon < 1:
        return 0, witness1, witness2, dists

    # if the face is an edge, remove potential duplicates
    if nface2 == 2 and npolygon > 2:
        best1 = int(0)
        best2 = int(1)
        max_d = float(0.0)
        for i in range(npolygon):
            polygon_out_i = polygon_out[i]
            for j in range(i + 1, npolygon):
                diff = polygon_out[j] - polygon_out_i
                d2 = wp.dot(diff, diff)
                if d2 > max_d:
                    max_d = d2
                    best1 = i
                    best2 = j

        w1, w2, d = _witness_on_face(polygon_out[best1], face1[0], n, dir)
        witness1[0] = w1
        witness2[0] = w2
        dists[0] = d

        w1, w2, d = _witness_on_face(polygon_out[best2], face1[0], n, dir)
        witness1[1] = w1
        witness2[1] = w2
        dists[1] = d

        return 2, witness1, witness2, dists

    if npolygon > 4:
        quad = _polygon_quad(polygon_out, npolygon)
        for i in range(4):
            w1, w2, d = _witness_on_face(polygon_out[quad[i]], face1[0], n, dir)
            witness1[i] = w1
            witness2[i] = w2
            dists[i] = d
        return 4, witness1, witness2, dists

    # no pruning needed
    for i in range(npolygon):
        w1, w2, d = _witness_on_face(polygon_out[i], face1[0], n, dir)
        witness1[i] = w1
        witness2[i] = w2
        dists[i] = d
    return npolygon, witness1, witness2, dists


@wp.func
def _set_edge(
    # In:
    v: wp.vec3,
    endvert_in: wp.array[wp.vec3],
    end: int,
    # Out:
    face_out: wp.array[wp.vec3],
) -> int:
    face_out[0] = v
    face_out[1] = endvert_in[end]
    return 2


# recover multiple contacts from EPA polytope
@wp.func
def multicontact(
    # In:
    polygon: wp.array[wp.vec3],
    clipped: wp.array[wp.vec3],
    plane_normal: wp.array[wp.vec3],
    plane_dist: wp.array[float],
    idx1: wp.array[int],
    idx2: wp.array[int],
    n1: wp.array[wp.vec3],
    n2: wp.array[wp.vec3],
    endvert: wp.array[wp.vec3],
    face1: wp.array[wp.vec3],
    face2: wp.array[wp.vec3],
    epa_vert: wp.array[wp.vec3],
    epa_vert_index: wp.array[int],
    epa_face: int,
    x1: wp.vec3,
    x2: wp.vec3,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
) -> Tuple[int, mat43, mat43, wp.vec4]:
    witness1 = mat43()
    witness2 = mat43()
    dists = wp.vec4()
    witness1[0] = x1
    witness2[0] = x2

    if geomtype1 == GeomType.MESH:
        vert = geom1.vert
        polynormal = geom1.mesh_polynormal
        polyvertadr = geom1.mesh_polyvertadr
        polyvertnum = geom1.mesh_polyvertnum
        polyvert = geom1.mesh_polyvert
        polymapadr = geom1.mesh_polymapadr
        polymapnum = geom1.mesh_polymapnum
        polymap = geom1.mesh_polymap
    elif geomtype2 == GeomType.MESH:
        vert = geom2.vert
        polynormal = geom2.mesh_polynormal
        polyvertadr = geom2.mesh_polyvertadr
        polyvertnum = geom2.mesh_polyvertnum
        polyvert = geom2.mesh_polyvert
        polymapadr = geom2.mesh_polymapadr
        polymapnum = geom2.mesh_polymapnum
        polymap = geom2.mesh_polymap

    face = _get_face_verts(epa_face)

    # get dimensions of features of geoms 1 and 2
    nface1, feature_index1, feature_vertex1 = _feature_dim(
        face, epa_vert_index, epa_vert, 0
    )
    nface2, feature_index2, feature_vertex2 = _feature_dim(
        face, epa_vert_index, epa_vert, 1
    )
    v1 = feature_vertex1[0]
    v2 = feature_vertex2[0]

    dir = x2 - x1
    dir_neg = -dir

    # get all possible face normals for each geom
    nnorms1 = 0
    nnorms2 = 0
    if geomtype1 == GeomType.BOX:
        nnorms1 = _box_normals(nface1, feature_index1, geom1.rot, dir_neg, n1, idx1)
    elif geomtype1 == GeomType.MESH:
        nnorms1 = _mesh_normals(
            nface1,
            feature_index1,
            geom1.rot,
            geom1.vertadr,
            geom1.mesh_polyadr,
            polynormal,
            polymapadr,
            polymapnum,
            polymap,
            n1,
            idx1,
        )
    elif geomtype1 == GeomType.CYLINDER:
        nnorms1 = _cylinder_normals(nface1, feature_index1, geom1.rot, n1, idx1)

    if geomtype2 == GeomType.BOX:
        nnorms2 = _box_normals(nface2, feature_index2, geom2.rot, dir, n2, idx2)
    elif geomtype2 == GeomType.MESH:
        nnorms2 = _mesh_normals(
            nface2,
            feature_index2,
            geom2.rot,
            geom2.vertadr,
            geom2.mesh_polyadr,
            polynormal,
            polymapadr,
            polymapnum,
            polymap,
            n2,
            idx2,
        )
    elif geomtype2 == GeomType.CYLINDER:
        nnorms2 = _cylinder_normals(nface2, feature_index2, geom2.rot, n2, idx2)

    # determine if any two face normals match
    is_edge_contact_geom1 = 0
    is_edge_contact_geom2 = 0
    nres, res = _aligned_faces(n1, nnorms1, n2, nnorms2, dir)
    if not nres:
        # check if edge-face collision
        if nface1 < 3 and nnorms2 and (nface1 <= nface2 or not nnorms1):
            nnorms1 = 0
            if geomtype1 == GeomType.BOX:
                nnorms1, v1 = _box_edge_normals(
                    nface1,
                    geom1.rot,
                    geom1.pos,
                    geom1.size,
                    feature_index1[0],
                    feature_index1[1],
                    n1,
                    endvert,
                )
            elif geomtype1 == GeomType.MESH:
                nnorms1, v1 = _mesh_edge_normals(
                    nface1,
                    geom1.rot,
                    geom1.pos,
                    geom1.vertadr,
                    geom1.mesh_polyadr,
                    geom1.vert,
                    polyvertadr,
                    polyvertnum,
                    polyvert,
                    polymapadr,
                    polymapnum,
                    polymap,
                    feature_index1[0],
                    feature_index1[1],
                    n1,
                    endvert,
                )
            elif geomtype1 == GeomType.CYLINDER:
                nnorms1, v1 = _cylinder_edge_normals(
                    nface1,
                    geom1.rot,
                    geom1.pos,
                    geom1.size,
                    geom1.margin,
                    feature_vertex1[0],
                    feature_index1[0],
                    n1,
                    endvert,
                )
            elif geomtype1 == GeomType.CAPSULE:
                nnorms1, v1 = _capsule_edge_normals(
                    geom1.rot, geom1.pos, geom1.size, x1, n1, endvert
                )
            nres, res = _aligned_face_edge(n1, nnorms1, n2, nnorms2, dir)
            if not nres:
                return 1, witness1, witness2, dists
            is_edge_contact_geom1 = 1

        # check if face-edge collision
        elif nface2 < 3:
            nnorms2 = 0
            if geomtype2 == GeomType.BOX:
                nnorms2, v2 = _box_edge_normals(
                    nface2,
                    geom2.rot,
                    geom2.pos,
                    geom2.size,
                    feature_index2[0],
                    feature_index2[1],
                    n2,
                    endvert,
                )
            elif geomtype2 == GeomType.MESH:
                nnorms2, v2 = _mesh_edge_normals(
                    nface2,
                    geom2.rot,
                    geom2.pos,
                    geom2.vertadr,
                    geom2.mesh_polyadr,
                    geom2.vert,
                    polyvertadr,
                    polyvertnum,
                    polyvert,
                    polymapadr,
                    polymapnum,
                    polymap,
                    feature_index2[0],
                    feature_index2[1],
                    n2,
                    endvert,
                )
            elif geomtype2 == GeomType.CYLINDER:
                nnorms2, v2 = _cylinder_edge_normals(
                    nface2,
                    geom2.rot,
                    geom2.pos,
                    geom2.size,
                    geom2.margin,
                    feature_vertex2[0],
                    feature_index2[0],
                    n2,
                    endvert,
                )
            elif geomtype2 == GeomType.CAPSULE:
                nnorms2, v2 = _capsule_edge_normals(
                    geom2.rot, geom2.pos, geom2.size, x2, n2, endvert
                )
            nres, res = _aligned_face_edge(n2, nnorms2, n1, nnorms1, dir_neg)
            if not nres:
                return 1, witness1, witness2, dists
            is_edge_contact_geom2 = 1
        else:
            # no multi-contact
            return 1, witness1, witness2, dists

    i = res[0]
    j = res[1]

    # recover geom1 matching edge or face
    if is_edge_contact_geom1:
        nface1 = _set_edge(v1, endvert, i, face1)
    else:
        ind = wp.where(is_edge_contact_geom2, idx1[j], idx1[i])
        if geomtype1 == GeomType.BOX:
            nface1 = _box_face(geom1.rot, geom1.pos, geom1.size, ind, face1)
        elif geomtype1 == GeomType.MESH:
            nface1 = _mesh_face(
                geom1.rot,
                geom1.pos,
                geom1.vertadr,
                geom1.mesh_polyadr,
                vert,
                polyvertadr,
                polyvertnum,
                polyvert,
                ind,
                face1,
            )
        elif geomtype1 == GeomType.CYLINDER:
            nface1 = _cylinder_face(geom1.rot, geom1.pos, geom1.size, ind, face1)

    # recover geom2 matching edge or face
    if is_edge_contact_geom2:
        nface2 = _set_edge(v2, endvert, i, face2)
    else:
        if geomtype2 == GeomType.BOX:
            nface2 = _box_face(geom2.rot, geom2.pos, geom2.size, idx2[j], face2)
        elif geomtype2 == GeomType.MESH:
            nface2 = _mesh_face(
                geom2.rot,
                geom2.pos,
                geom2.vertadr,
                geom2.mesh_polyadr,
                vert,
                polyvertadr,
                polyvertnum,
                polyvert,
                idx2[j],
                face2,
            )
        elif geomtype2 == GeomType.CYLINDER:
            nface2 = _cylinder_face(geom2.rot, geom2.pos, geom2.size, idx2[j], face2)

    # remaining uninflated margins (capsule edges are already inflated via x1/x2)
    margin1 = wp.where(geomtype1 != GeomType.CAPSULE, 0.5 * geom1.margin, 0.0)
    margin2 = wp.where(geomtype2 != GeomType.CAPSULE, 0.5 * geom2.margin, 0.0)
    margin = margin1 + margin2

    # face1 is an edge; clip face1 against face2
    if is_edge_contact_geom1:
        wit_dir = -n2[j]
        normal = wit_dir
        nclipped, clipped1, clipped2, d = _polygon_clip(
            plane_normal,
            plane_dist,
            face2,
            nface2,
            face1,
            nface1,
            n2[j],
            wit_dir,
            margin,
            polygon,
            clipped,
        )
        # the faces were flipped in calling _polygon_clip so we need to flip them back
        clipped_w1 = clipped2
        clipped_w2 = clipped1
    # face2 is an edge; clip face2 against face1
    elif is_edge_contact_geom2:
        wit_dir = -n1[j]
        normal = n1[j]
        nclipped, clipped_w1, clipped_w2, d = _polygon_clip(
            plane_normal,
            plane_dist,
            face1,
            nface1,
            face2,
            nface2,
            n1[j],
            wit_dir,
            margin,
            polygon,
            clipped,
        )
    # face-face collision
    else:
        wit_dir = n2[j]
        normal = -n2[j]
        nclipped, clipped_w1, clipped_w2, d = _polygon_clip(
            plane_normal,
            plane_dist,
            face1,
            nface1,
            face2,
            nface2,
            n1[i],
            wit_dir,
            margin,
            polygon,
            clipped,
        )

    if nclipped < 1:
        return 1, witness1, witness2, dists

    if margin1 != 0.0 or margin2 != 0.0:
        for k in range(nclipped):
            if margin1 != 0.0:
                clipped_w1[k] = clipped_w1[k] + margin1 * normal
            if margin2 != 0.0:
                clipped_w2[k] = clipped_w2[k] - margin2 * normal
            d[k] -= margin

    return nclipped, clipped_w1, clipped_w2, d
