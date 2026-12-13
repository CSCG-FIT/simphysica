# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Plane/convex-mesh manifold geometry for the rigid solver primitive dispatch.

Support and polygon tie-breaking follow collision_primitive.plane_convex and
its hull4f reduction (see LICENSE.MuJoCo-Warp). Vertices, connectivity and
incident polygons come from the compiled, per-geometry device view.
"""

import warp as wp

from .contact_math import contact_frame
from .primitive_contact_writer import write_contact
from .rigid_types import MAXVAL, Geom, mat43, vec5


@wp.func
def _support(mesh: Geom, direction: wp.vec3):
    if mesh.graphadr < 0 or mesh.vertnum < 10:
        best = int(-1)
        score = wp.float32(-MAXVAL)
        for i in range(mesh.vertnum):
            candidate = wp.dot(direction, mesh.vert[mesh.vertadr + i])
            if candidate > score:
                score = candidate
                best = i
        return best

    # rigid convex graph packs adjacency offsets, vertex IDs and terminated
    # neighbor lists. Starting at vertex zero preserves the anchor on flat faces.
    n = mesh.graph[mesh.graphadr]
    offsets = mesh.graphadr + 2
    ids = offsets + n
    neighbors = ids + n
    node = int(0)
    score = wp.dot(direction, mesh.vert[mesh.vertadr + mesh.graph[ids]])
    while True:
        before = node
        link = mesh.graph[offsets + node]
        other = mesh.graph[neighbors + link]
        while other >= 0:
            vertex = mesh.graph[ids + other]
            candidate = wp.dot(direction, mesh.vert[mesh.vertadr + vertex])
            if candidate > score:
                score = candidate
                node = other
            link += 1
            other = mesh.graph[neighbors + link]
        if before == node:
            break
    return mesh.graph[ids + node]


@wp.func
def _quad_area(mesh: Geom, first: int, corners: wp.vec4i):
    a = mesh.vert[mesh.vertadr + mesh.mesh_polyvert[first + corners[0]]]
    b = mesh.vert[mesh.vertadr + mesh.mesh_polyvert[first + corners[1]]]
    c = mesh.vert[mesh.vertadr + mesh.mesh_polyvert[first + corners[2]]]
    d = mesh.vert[mesh.vertadr + mesh.mesh_polyvert[first + corners[3]]]
    return 0.5 * wp.length(wp.cross(a - c, b - d))


@wp.func
def _face_corners(mesh: Geom, first: int, count: int, anchor: int):
    corners = wp.vec4i(
        anchor, (anchor + 1) % count, (anchor + 2) % count, (anchor + 3) % count
    )
    if count > 4:
        # Anchored rotating calipers. Grow D, then C, then B. Equal areas keep
        # the previous corner, which matters for symmetric mesh polygons.
        area = _quad_area(mesh, first, corners)
        while True:
            trial = wp.vec4i(corners)
            trial[3] = (corners[3] + 1) % count
            new_area = _quad_area(mesh, first, trial)
            if new_area <= area:
                break
            corners = trial
            area = new_area
            for k in range(2):
                index = 2 - k
                while True:
                    trial = wp.vec4i(corners)
                    trial[index] = (corners[index] + 1) % count
                    new_area = _quad_area(mesh, first, trial)
                    if new_area <= area:
                        break
                    corners = trial
                    area = new_area
    return corners


@wp.func
def plane_mesh_manifold(
    normal: wp.vec3, plane_pos: wp.vec3, convex: Geom, margin_plus_gap: float
):
    distances = wp.vec4(MAXVAL)
    points = mat43()
    local_n = wp.transpose(convex.rot) @ normal
    vertex = _support(convex, -local_n)
    if vertex < 0:
        return distances, points, normal

    p = convex.pos + convex.rot @ convex.vert[convex.vertadr + vertex]
    distance = wp.dot(normal, p - plane_pos)
    distances[0] = distance
    points[0] = p - 0.5 * distance * normal
    if distance > margin_plus_gap or convex.mesh_polynum <= 0:
        return distances, points, normal

    v = convex.vertadr + vertex
    face = int(-1)
    alignment = wp.float32(1.0)
    for k in range(convex.mesh_polymapnum[v]):
        polygon = (
            convex.mesh_polyadr + convex.mesh_polymap[convex.mesh_polymapadr[v] + k]
        )
        cosine = wp.dot(convex.mesh_polynormal[polygon], local_n)
        if cosine < alignment:
            face = polygon
            alignment = cosine
    if face < 0:
        return distances, points, normal
    first = convex.mesh_polyvertadr[face]
    count = convex.mesh_polyvertnum[face]
    if count <= 1:
        return distances, points, normal
    anchor = int(0)
    for k in range(count):
        if convex.mesh_polyvert[first + k] == vertex:
            anchor = k
            break
    corners = _face_corners(convex, first, count, anchor)
    slot = int(1)
    for k in range(1, wp.min(4, count)):
        v = convex.mesh_polyvert[first + corners[k]]
        p = convex.pos + convex.rot @ convex.vert[convex.vertadr + v]
        if wp.dot(normal, p - convex.pos) > 0.0:
            continue
        distance = wp.dot(normal, p - plane_pos)
        distances[slot] = distance
        points[slot] = p - 0.5 * distance * normal
        slot += 1
    return distances, points, normal


@wp.func
def plane_mesh_wrapper(
    capacity: int,
    plane: Geom,
    mesh: Geom,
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
    distances, points, normal = plane_mesh_manifold(
        plane.normal, plane.pos, mesh, margin + gap
    )
    frame = contact_frame(normal)
    for slot in range(4):
        write_contact(
            capacity,
            slot,
            distances[slot],
            points[slot],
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
