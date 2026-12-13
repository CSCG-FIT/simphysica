# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""GJK distance iteration and cached support search for rigid convex pairs.

Ported from MuJoCo-Warp 3.17 (see LICENSE.MuJoCo-Warp). Meshes use the
compiled hull adjacency graph when present. The primary distance iteration
uses local simplex reduction and reinflates witnesses for shallow contacts on
rounded or margin-bearing shapes. Deep overlaps hand off to the local EPA;
heightfields never enter this driver.
"""

from typing import Tuple

import warp as wp

from .contact_math import MINVAL
from .rigid_types import Geom, GeomType, GJKResult, SupportPoint, mat43

FLOAT_MIN = -1e30
FLOAT_MAX = 1e30
MINVAL2 = 1e-30


# Barycentric simplex reduction. The last vertex is the newest support point.
# Preserve the projection order, strict region signs and first-minimum tie
# breaks used for this ordered simplex; a generic nearest-point routine need
# not retain the same feature witnesses.


@wp.func
def _det3(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3) -> float:
    return wp.dot(v1, wp.cross(v2, v3))


@wp.func
def _same_sign(a: float, b: float) -> int:
    if a > 0.0 and b > 0.0:
        return 1
    if a < 0.0 and b < 0.0:
        return -1
    return 0


@wp.func
def _project_origin_line(v1: wp.vec3, v2: wp.vec3) -> wp.vec3:
    diff = v2 - v1
    scl = -(wp.dot(v2, diff) / wp.dot(diff, diff))
    return v2 + scl * diff


@wp.func
def _project_origin_plane(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3) -> Tuple[wp.vec3, int]:
    z = wp.vec3(0.0)
    diff21 = v2 - v1
    diff31 = v3 - v1
    diff32 = v3 - v2

    # n = (v1 - v2) x (v3 - v2)
    n = wp.cross(diff32, diff21)
    nv = wp.dot(n, v2)
    nn = wp.dot(n, n)
    if nn == 0.0:
        return z, 1
    if nv != 0.0 and nn > MINVAL:
        return (nv / nn) * n, 0

    # n = (v2 - v1) x (v3 - v1)
    n = wp.cross(diff21, diff31)
    nv = wp.dot(n, v1)
    nn = wp.dot(n, n)
    if nn == 0.0:
        return z, 1
    if nv != 0.0 and nn > MINVAL:
        return (nv / nn) * n, 0

    # n = (v1 - v3) x (v2 - v3)
    n = wp.cross(diff31, diff32)
    nv = wp.dot(n, v3)
    nn = wp.dot(n, n)
    return (nv / nn) * n, 0


@wp.func
def _S1D(s1: wp.vec3, s2: wp.vec3) -> wp.vec2:
    # find projection of origin onto the 1-simplex:
    p_o = _project_origin_line(s1, s2)

    # find the axis with the largest projection "shadow" of the simplex
    mu_max = s1[0] - s2[0]
    index = 0

    mu = s1[1] - s2[1]
    if wp.abs(mu) >= wp.abs(mu_max):
        mu_max = mu
        index = 1

    mu = s1[2] - s2[2]
    if wp.abs(mu) >= wp.abs(mu_max):
        mu_max = mu
        index = 2

    C1 = p_o[index] - s2[index]
    C2 = s1[index] - p_o[index]

    # inside the simplex
    if _same_sign(mu_max, C1) and _same_sign(mu_max, C2):
        return wp.vec2(C1 / mu_max, C2 / mu_max)
    return wp.vec2(0.0, 1.0)


@wp.func
def _S2D(s1: wp.vec3, s2: wp.vec3, s3: wp.vec3) -> wp.vec3:
    # project origin onto affine hull of the simplex
    p_o, ret = _project_origin_plane(s1, s2, s3)
    if ret:
        v = _S1D(s1, s2)
        return wp.vec3(v[0], v[1], 0.0)

    # Below are the minors M_i4 of the matrix M given by
    # [[ s1_x, s2_x, s3_x, s4_x ],
    #  [ s1_y, s2_y, s3_y, s4_y ],
    #  [ s1_z, s2_z, s3_z, s4_z ],
    #  [ 1,    1,    1,    1    ]]
    M_14 = (
        s2[1] * s3[2]
        - s2[2] * s3[1]
        - s1[1] * s3[2]
        + s1[2] * s3[1]
        + s1[1] * s2[2]
        - s1[2] * s2[1]
    )
    M_24 = (
        s2[0] * s3[2]
        - s2[2] * s3[0]
        - s1[0] * s3[2]
        + s1[2] * s3[0]
        + s1[0] * s2[2]
        - s1[2] * s2[0]
    )
    M_34 = (
        s2[0] * s3[1]
        - s2[1] * s3[0]
        - s1[0] * s3[1]
        + s1[1] * s3[0]
        + s1[0] * s2[1]
        - s1[1] * s2[0]
    )

    # exclude the axis with the largest projection of the simplex using the computed minors
    M_max = 0.0
    s1_2D = wp.vec2(0.0)
    s2_2D = wp.vec2(0.0)
    s3_2D = wp.vec2(0.0)
    p_o_2D = wp.vec2(0.0)

    mu1 = wp.abs(M_14)
    mu2 = wp.abs(M_24)
    mu3 = wp.abs(M_34)

    if mu1 >= mu2 and mu1 >= mu3:
        M_max = M_14
        s1_2D[0] = s1[1]
        s1_2D[1] = s1[2]

        s2_2D[0] = s2[1]
        s2_2D[1] = s2[2]

        s3_2D[0] = s3[1]
        s3_2D[1] = s3[2]

        p_o_2D[0] = p_o[1]
        p_o_2D[1] = p_o[2]
    elif mu2 >= mu3:
        M_max = M_24
        s1_2D[0] = s1[0]
        s1_2D[1] = s1[2]

        s2_2D[0] = s2[0]
        s2_2D[1] = s2[2]

        s3_2D[0] = s3[0]
        s3_2D[1] = s3[2]

        p_o_2D[0] = p_o[0]
        p_o_2D[1] = p_o[2]
    else:
        M_max = M_34
        s1_2D[0] = s1[0]
        s1_2D[1] = s1[1]

        s2_2D[0] = s2[0]
        s2_2D[1] = s2[1]

        s3_2D[0] = s3[0]
        s3_2D[1] = s3[1]

        p_o_2D[0] = p_o[0]
        p_o_2D[1] = p_o[1]

    # compute the cofactors C3i of the following matrix:
    # [[ s1_2D[0] - p_o_2D[0], s2_2D[0] - p_o_2D[0], s3_2D[0] - p_o_2D[0] ],
    #  [ s1_2D[1] - p_o_2D[1], s2_2D[1] - p_o_2D[1], s3_2D[1] - p_o_2D[1] ],
    #  [ 1,                    1,                    1                    ]]

    # C31 corresponds to the signed area of 2-simplex: (p_o_2D, s2_2D, s3_2D)
    C31 = (
        p_o_2D[0] * s2_2D[1]
        + p_o_2D[1] * s3_2D[0]
        + s2_2D[0] * s3_2D[1]
        - p_o_2D[0] * s3_2D[1]
        - p_o_2D[1] * s2_2D[0]
        - s3_2D[0] * s2_2D[1]
    )

    # C32 corresponds to the signed area of 2-simplex: (_po_2D, s1_2D, s3_2D)
    C32 = (
        p_o_2D[0] * s3_2D[1]
        + p_o_2D[1] * s1_2D[0]
        + s3_2D[0] * s1_2D[1]
        - p_o_2D[0] * s1_2D[1]
        - p_o_2D[1] * s3_2D[0]
        - s1_2D[0] * s3_2D[1]
    )

    # C33 corresponds to the signed area of 2-simplex: (p_o_2D, s1_2D, s2_2D)
    C33 = (
        p_o_2D[0] * s1_2D[1]
        + p_o_2D[1] * s2_2D[0]
        + s1_2D[0] * s2_2D[1]
        - p_o_2D[0] * s2_2D[1]
        - p_o_2D[1] * s1_2D[0]
        - s2_2D[0] * s1_2D[1]
    )

    comp1 = _same_sign(M_max, C31)
    comp2 = _same_sign(M_max, C32)
    comp3 = _same_sign(M_max, C33)

    # all the same sign, p_o is inside the 2-simplex
    if comp1 and comp2 and comp3:
        return wp.vec3(C31 / M_max, C32 / M_max, C33 / M_max)

    # find the smallest distance, and use the corresponding barycentric coordinates
    dmin = FLOAT_MAX
    lmbda = wp.vec3(0.0, 0.0, 0.0)

    if not comp1:
        sublmbda = _S1D(s2, s3)
        x = sublmbda[0] * s2 + sublmbda[1] * s3
        d = wp.dot(x, x)
        lmbda[0] = 0.0
        lmbda[1] = sublmbda[0]
        lmbda[2] = sublmbda[1]
        dmin = d

    if not comp2:
        sublmbda = _S1D(s1, s3)
        x = sublmbda[0] * s1 + sublmbda[1] * s3
        d = wp.dot(x, x)
        if d < dmin:
            lmbda[0] = sublmbda[0]
            lmbda[1] = 0.0
            lmbda[2] = sublmbda[1]
            dmin = d

    if not comp3:
        sublmbda = _S1D(s1, s2)
        x = sublmbda[0] * s1 + sublmbda[1] * s2
        d = wp.dot(x, x)
        if d < dmin:
            lmbda[0] = sublmbda[0]
            lmbda[1] = sublmbda[1]
            lmbda[2] = 0.0
    return lmbda


@wp.func
def _S3D(s1: wp.vec3, s2: wp.vec3, s3: wp.vec3, s4: wp.vec3) -> wp.vec4:
    #  [[ s1_x, s2_x, s3_x, s4_x ],
    #   [ s1_y, s2_y, s3_y, s4_y ],
    #   [ s1_z, s2_z, s3_z, s4_z ],
    #   [ 1,    1,    1,    1    ]]
    # we want to solve M*lambda = P, where P = [p_x, p_y, p_z, 1] with [p_x, p_y, p_z] is the
    # origin projected onto the simplex

    # compute cofactors to find det(M)
    C41 = -_det3(s2, s3, s4)
    C42 = _det3(s1, s3, s4)
    C43 = -_det3(s1, s2, s4)
    C44 = _det3(s1, s2, s3)

    # NOTE: m_det = 6*SignVol(simplex) with C4i corresponding to the volume of the 3-simplex
    # with vertices {s1, s2, s3, 0} - si
    m_det = C41 + C42 + C43 + C44

    comp1 = _same_sign(m_det, C41)
    comp2 = _same_sign(m_det, C42)
    comp3 = _same_sign(m_det, C43)
    comp4 = _same_sign(m_det, C44)

    # if all signs are the same then the origin is inside the simplex
    if comp1 and comp2 and comp3 and comp4:
        return wp.vec4(C41 / m_det, C42 / m_det, C43 / m_det, C44 / m_det)

    # find the smallest distance, and use the corresponding barycentric coordinates
    lmbda = wp.vec4(0.0, 0.0, 0.0, 0.0)
    dmin = FLOAT_MAX

    if not comp1:
        sublmbda = _S2D(s2, s3, s4)
        x = sublmbda[0] * s2 + sublmbda[1] * s3 + sublmbda[2] * s4
        d = wp.dot(x, x)
        lmbda[0] = 0.0
        lmbda[1] = sublmbda[0]
        lmbda[2] = sublmbda[1]
        lmbda[3] = sublmbda[2]
        dmin = d

    if not comp2:
        sublmbda = _S2D(s1, s3, s4)
        x = sublmbda[0] * s1 + sublmbda[1] * s3 + sublmbda[2] * s4
        d = wp.dot(x, x)
        if d < dmin:
            lmbda[0] = sublmbda[0]
            lmbda[1] = 0.0
            lmbda[2] = sublmbda[1]
            lmbda[3] = sublmbda[2]
            dmin = d

    if not comp3:
        sublmbda = _S2D(s1, s2, s4)
        x = sublmbda[0] * s1 + sublmbda[1] * s2 + sublmbda[2] * s4
        d = wp.dot(x, x)
        if d < dmin:
            lmbda[0] = sublmbda[0]
            lmbda[1] = sublmbda[1]
            lmbda[2] = 0.0
            lmbda[3] = sublmbda[2]
            dmin = d

    if not comp4:
        sublmbda = _S2D(s1, s2, s3)
        x = sublmbda[0] * s1 + sublmbda[1] * s2 + sublmbda[2] * s3
        d = wp.dot(x, x)
        if d < dmin:
            lmbda[0] = sublmbda[0]
            lmbda[1] = sublmbda[1]
            lmbda[2] = sublmbda[2]
            lmbda[3] = 0.0
    return lmbda


@wp.func
def subdistance(n: int, simplex: mat43) -> wp.vec4:
    if n == 4:
        return _S3D(simplex[0], simplex[1], simplex[2], simplex[3])
    if n == 3:
        lmbda3 = _S2D(simplex[0], simplex[1], simplex[2])
        return wp.vec4(lmbda3[0], lmbda3[1], lmbda3[2], 0.0)
    if n == 2:
        lmbda2 = _S1D(simplex[0], simplex[1])
        return wp.vec4(lmbda2[0], lmbda2[1], 0.0, 0.0)
    return wp.vec4(1.0, 0.0, 0.0, 0.0)


@wp.func
def _discrete_geoms(g1: int, g2: int) -> bool:
    """Both geoms have finitely many support vertices (mesh, box, height field)."""
    return (g1 == GeomType.MESH or g1 == GeomType.BOX or g1 == GeomType.HFIELD) and (
        g2 == GeomType.MESH or g2 == GeomType.BOX or g2 == GeomType.HFIELD
    )


@wp.func
def _supports_multiccd(
    geom1: Geom, geom2: Geom, geomtype1: int, geomtype2: int
) -> bool:
    """A face meets a face, or a capsule edge meets a face."""
    face1 = (
        geomtype1 == GeomType.BOX
        or geomtype1 == GeomType.MESH
        or geomtype1 == GeomType.CYLINDER
    )
    face2 = (
        geomtype2 == GeomType.BOX
        or geomtype2 == GeomType.MESH
        or geomtype2 == GeomType.CYLINDER
    )
    edge1 = geomtype1 == GeomType.CAPSULE
    edge2 = geomtype2 == GeomType.CAPSULE
    return (face1 and face2) or (edge1 and face2) or (face1 and edge2)


@wp.func
def _linear_combine(n: int, scl: wp.vec4, mat: mat43) -> wp.vec3:
    """Barycentric combination of the first n simplex rows."""
    if n == 1:
        return scl[0] * mat[0]
    if n == 2:
        return scl[0] * mat[0] + scl[1] * mat[1]
    if n == 3:
        return scl[0] * mat[0] + scl[1] * mat[1] + scl[2] * mat[2]
    return scl[0] * mat[0] + scl[1] * mat[1] + scl[2] * mat[2] + scl[3] * mat[3]


@wp.func
def support(geom: Geom, geomtype: int, dir: wp.vec3) -> SupportPoint:
    sp = SupportPoint()
    sp.cached_index = -1
    sp.vertex_index = -1
    if geomtype == GeomType.SPHERE:
        sp.point = geom.pos + (geom.size[0] + 0.5 * geom.margin) * dir
        return sp

    local_dir = wp.transpose(geom.rot) @ dir
    if geomtype == GeomType.BOX:
        tmp = wp.sign(local_dir)
        res = wp.cw_mul(tmp, geom.size)
        sp.point = geom.rot @ res + geom.pos
        sp.vertex_index = wp.where(tmp[0] > 0.0, 1, 0)
        sp.vertex_index += wp.where(tmp[1] > 0.0, 2, 0)
        sp.vertex_index += wp.where(tmp[2] > 0.0, 4, 0)
    elif geomtype == GeomType.CAPSULE:
        res = local_dir * geom.size[0]
        # add cylinder contribution
        res[2] += wp.sign(local_dir[2]) * geom.size[1]
        sp.point = geom.rot @ res + geom.pos
    elif geomtype == GeomType.ELLIPSOID:
        res = wp.cw_mul(local_dir, geom.size)
        res = wp.normalize(res)
        # transform to ellipsoid
        res = wp.cw_mul(res, geom.size)
        sp.point = geom.rot @ res + geom.pos
    elif geomtype == GeomType.CYLINDER:
        res = wp.vec3(0.0, 0.0, 0.0)
        # set result in XY plane: support on circle
        d = wp.sqrt(local_dir[0] * local_dir[0] + local_dir[1] * local_dir[1])
        if d > MINVAL:
            scl = geom.size[0] / d
            res[0] = local_dir[0] * scl
            res[1] = local_dir[1] * scl
        # set result in Z direction
        res[2] = wp.where(local_dir[2] >= 0.0, geom.size[1], -geom.size[1])
        sp.vertex_index = wp.where(local_dir[2] >= 0.0, 0, 1)
        sp.point = geom.rot @ res + geom.pos
    elif geomtype == GeomType.MESH:
        max_dist = float(FLOAT_MIN)
        if geom.graphadr == -1 or geom.vertnum < 10:
            if geom.index > -1:
                sp.cached_index = geom.index
                max_dist = wp.dot(geom.vert[geom.index], local_dir)
                sp.point = geom.vert[geom.index]
            # exhaustive search over all vertices
            for i in range(geom.vertnum):
                vert = geom.vert[geom.vertadr + i]
                dist = wp.dot(vert, local_dir)
                if dist > max_dist:
                    max_dist = dist
                    sp.point = vert
                    sp.cached_index = geom.vertadr + i
            sp.vertex_index = sp.cached_index - geom.vertadr
        else:
            numvert = geom.graph[geom.graphadr]
            vert_edgeadr = geom.graphadr + 2
            vert_globalid = geom.graphadr + 2 + numvert
            edge_localid = geom.graphadr + 2 + 2 * numvert
            prev = int(-1)
            imax = wp.where(geom.index > -1, geom.index, 0)
            max_dist = wp.dot(
                local_dir, geom.vert[geom.vertadr + geom.graph[vert_globalid + imax]]
            )

            # hillclimb until no change
            while imax != prev:
                prev = imax
                i = geom.graph[vert_edgeadr + imax]
                subidx = geom.graph[edge_localid + i]
                while subidx >= 0:
                    idx = geom.graph[vert_globalid + subidx]
                    dist = wp.dot(local_dir, geom.vert[geom.vertadr + idx])
                    imax = wp.where(dist > max_dist, subidx, imax)
                    max_dist = wp.where(dist > max_dist, dist, max_dist)
                    i += 1
                    subidx = geom.graph[edge_localid + i]

            sp.cached_index = imax
            sp.vertex_index = geom.graph[vert_globalid + imax]
            sp.point = geom.vert[geom.vertadr + sp.vertex_index]

        sp.point = geom.rot @ sp.point + geom.pos
    if geom.margin > 0.0:
        sp.point += dir * (0.5 * geom.margin)
    return sp


@wp.func
def _gjk_support(
    # In:
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_k: wp.vec3,
    x_norm: float,
    simplex: mat43,
    n: int,
    is_discrete: bool,
) -> Tuple[SupportPoint, SupportPoint]:
    dir_neg = x_k / x_norm

    # tuning for discrete geoms when direction is noisy
    if is_discrete and x_norm < 1e-4:
        if n == 2:
            edge = simplex[1] - simplex[0]
            edge_norm2 = wp.dot(edge, edge)
            if edge_norm2 > MINVAL2:
                proj = wp.dot(dir_neg, edge) / edge_norm2
                dir_neg = dir_neg - proj * edge
                dir_norm = wp.length(dir_neg)
                if dir_norm > MINVAL:
                    dir_neg = dir_neg / dir_norm
        elif n == 3:
            e1 = simplex[1] - simplex[0]
            e2 = simplex[2] - simplex[0]
            normal = wp.cross(e1, e2)
            normal_norm = wp.length(normal)
            if normal_norm > MINVAL:
                dir_neg = wp.sign(wp.dot(dir_neg, normal)) * normal / normal_norm

    sp1 = support(geom1, geomtype1, -dir_neg)
    sp2 = support(geom2, geomtype2, dir_neg)
    return sp1, sp2


@wp.func
def gjk(
    # In:
    tolerance: float,
    gjk_iterations: int,
    geom1: Geom,
    geom2: Geom,
    x1_0: wp.vec3,
    x2_0: wp.vec3,
    geomtype1: int,
    geomtype2: int,
    cutoff: float,
    is_discrete: bool,
) -> GJKResult:
    """Find distance within a tolerance between two geoms."""
    simplex = mat43()
    simplex1 = mat43()
    simplex2 = mat43()
    simplex_index1 = wp.vec4i()
    simplex_index2 = wp.vec4i()
    n = int(0)
    lmbda = wp.vec4(1.0, 0.0, 0.0, 0.0)  # barycentric coordinates

    # for discrete geoms GJK is guaranteed to converge in a finite number of iterations
    # so we can ignore tolerance
    epsilon = wp.where(is_discrete, 0.0, 0.5 * tolerance * tolerance)
    min_norm = wp.where(is_discrete, MINVAL, tolerance)

    # set initial guess
    x_k = x1_0 - x2_0
    xnorm = wp.sqrt(wp.dot(x_k, x_k))
    xnorm_prev = float(0.0)

    for _ in range(gjk_iterations):
        if xnorm < min_norm or wp.abs(xnorm_prev - xnorm) < MINVAL:
            break

        # compute the support point with direction tuning
        sp1, sp2 = _gjk_support(
            geom1, geom2, geomtype1, geomtype2, x_k, xnorm, simplex, n, is_discrete
        )
        simplex1[n] = sp1.point
        geom1.index = sp1.cached_index
        simplex_index1[n] = sp1.vertex_index

        simplex2[n] = sp2.point
        geom2.index = sp2.cached_index
        simplex_index2[n] = sp2.vertex_index

        # compute the kth support point
        simplex[n] = simplex1[n] - simplex2[n]

        # stopping criteria using the Frank-Wolfe duality gap given by
        #  |f(x_k) - f(x_min)|^2 <= < grad f(x_k), (x_k - simplex[n]) >
        if wp.dot(x_k, x_k - simplex[n]) < epsilon:
            break

        # the lower bound on distance between the two geoms is (lower / x_norm)
        # if lower > 0, then the geoms are separated
        lower = wp.dot(x_k, simplex[n])
        if cutoff == 0.0:
            if lower > 0.0:
                result = GJKResult()
                result.separated = True
                result.dim = 0
                result.dist = FLOAT_MAX
                result.index1 = geom1.index
                result.index2 = geom2.index
                return result
        elif cutoff < FLOAT_MAX:
            if lower > 0.0 and lower >= cutoff * xnorm:
                result = GJKResult()
                result.separated = True
                result.dim = 0
                result.dist = FLOAT_MAX
                result.index1 = geom1.index
                result.index2 = geom2.index
                return result

        # run the distance subalgorithm to compute the barycentric coordinates
        # of the closest point to the origin in the simplex
        lmbda = subdistance(n + 1, simplex)

        # remove vertices from the simplex no longer needed
        n = int(0)
        for i in range(4):
            if lmbda[i] == 0.0:
                continue

            simplex[n] = simplex[i]
            simplex1[n] = simplex1[i]
            simplex2[n] = simplex2[i]
            simplex_index1[n] = simplex_index1[i]
            simplex_index2[n] = simplex_index2[i]
            lmbda[n] = lmbda[i]
            n += int(1)

        # SHOULD NOT OCCUR
        if n < 1:
            break

        # get the next iteration of x_k
        x_k = _linear_combine(n, lmbda, simplex)
        xnorm_prev = xnorm
        xnorm = wp.sqrt(wp.dot(x_k, x_k))

        # we have a tetrahedron containing the origin so return early
        if n == 4:
            break

    result = GJKResult()
    result.separated = False

    # compute the approximate witness points
    # if n is zero, then there was an immediate return meaning the initial points
    # are the witness points
    result.x1 = wp.where(n == 0, x1_0, _linear_combine(n, lmbda, simplex1))
    result.x2 = wp.where(n == 0, x2_0, _linear_combine(n, lmbda, simplex2))

    if xnorm > 0.0:
        dir = x_k / xnorm
        sp1 = support(geom1, geomtype1, -dir)
        sp2 = support(geom2, geomtype2, dir)
        result.separated = wp.dot(x_k, sp1.point - sp2.point) > 0.0

    # if 3-simplex and not separated, then the origin is contained in the simplex
    result.dist = wp.where(n == 4 and not result.separated, 0.0, xnorm)

    result.dim = n
    result.simplex1 = simplex1
    result.simplex2 = simplex2
    result.simplex_index1 = simplex_index1
    result.simplex_index2 = simplex_index2
    result.simplex = simplex
    result.index1 = geom1.index
    result.index2 = geom2.index
    return result


@wp.func
def inflate_witnesses(
    result: GJKResult, margin1: float, margin2: float
) -> Tuple[float, wp.vec3, wp.vec3]:
    """Restore the two surface witnesses from a finite separated-core GJK result.

    Offsets are distances (rounded radius plus half the contact margin, or
    just half the margin). The resulting signed distance includes margins;
    the contact writer's caller removes that convention after screening.
    """
    axis = wp.normalize(result.x2 - result.x1)
    x1 = result.x1
    x2 = result.x2
    if margin1 > 0.0:
        x1 += margin1 * axis
    if margin2 > 0.0:
        x2 -= margin2 * axis
    return result.dist - (margin1 + margin2), x1, x2


@wp.func
def gjk_phase(
    # In:
    tolerance: float,
    cutoff: float,
    gjk_iterations: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_1: wp.vec3,
    x_2: wp.vec3,
) -> Tuple[bool, float, int, wp.vec3, wp.vec3, GJKResult, Geom, Geom]:
    """Run GJK phase of CCD."""
    orig_margin1 = geom1.margin
    orig_margin2 = geom2.margin
    orig_size1 = geom1.size
    orig_size2 = geom2.size
    full_margin1 = 0.0
    full_margin2 = 0.0
    empty = GJKResult()

    # special handling for sphere, capsule, and margin (shrink to underlying geom)
    has_non_hfield_margin = _supports_multiccd(geom1, geom2, geomtype1, geomtype2) and (
        orig_margin1 > 0.0 or orig_margin2 > 0.0
    )
    if geomtype1 == GeomType.SPHERE or geomtype1 == GeomType.CAPSULE:
        full_margin1 = geom1.size[0] + 0.5 * orig_margin1
        geom1.margin = 0.0
        geom1.size = wp.vec3(0.0, geom1.size[1], geom1.size[2])
    elif has_non_hfield_margin:
        full_margin1 = 0.5 * orig_margin1
        geom1.margin = 0.0

    if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
        full_margin2 = geom2.size[0] + 0.5 * orig_margin2
        geom2.margin = 0.0
        geom2.size = wp.vec3(0.0, geom2.size[1], geom2.size[2])
    elif has_non_hfield_margin:
        full_margin2 = 0.5 * orig_margin2
        geom2.margin = 0.0

    if full_margin1 + full_margin2 > 0.0:
        is_discrete_shrunk = _discrete_geoms(geomtype1, geomtype2) and (
            geom1.margin == 0.0 and geom2.margin == 0.0
        )
        cutoff += full_margin1 + full_margin2
        result = gjk(
            tolerance,
            gjk_iterations,
            geom1,
            geom2,
            x_1,
            x_2,
            geomtype1,
            geomtype2,
            cutoff,
            is_discrete_shrunk,
        )
        geom1.index = result.index1
        geom2.index = result.index2

        # shallow penetration, inflate contact
        if result.dist > tolerance:
            if result.dist == FLOAT_MAX:
                geom1.margin = orig_margin1
                geom1.size = orig_size1
                geom2.margin = orig_margin2
                geom2.size = orig_size2
                return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2
            dist, x1, x2 = inflate_witnesses(result, full_margin1, full_margin2)
            geom1.margin = orig_margin1
            geom1.size = orig_size1
            geom2.margin = orig_margin2
            geom2.size = orig_size2
            return False, dist, 1, x1, x2, result, geom1, geom2

        # deep penetration: reset initial conditions and rerun GJK + EPA
        geom1.margin = orig_margin1
        geom1.size = orig_size1
        geom2.margin = orig_margin2
        geom2.size = orig_size2
        cutoff -= full_margin1 + full_margin2

    is_discrete = _discrete_geoms(geomtype1, geomtype2) and (
        geom1.margin == 0.0 and geom2.margin == 0.0
    )
    result = gjk(
        tolerance,
        gjk_iterations,
        geom1,
        geom2,
        x_1,
        x_2,
        geomtype1,
        geomtype2,
        cutoff,
        is_discrete,
    )
    geom1.index = result.index1
    geom2.index = result.index2

    # no penetration depth to recover
    if result.dist > tolerance or result.dim < 2 or result.separated:
        return False, result.dist, 1, result.x1, result.x2, empty, geom1, geom2

    return True, result.dist, 1, result.x1, result.x2, result, geom1, geom2
