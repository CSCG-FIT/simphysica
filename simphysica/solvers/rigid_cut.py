"""Planar surface-mesh cutting for rigid carrot pieces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class RigidPieceMesh:
    vertices: np.ndarray
    faces: np.ndarray
    velocity: np.ndarray


def blade_wedge_bisector_direction(
    vertices: np.ndarray,
    triangle_indices: np.ndarray,
    first_edge: tuple[int, int],
    second_edge: tuple[int, int],
) -> np.ndarray:
    """Return the centerline direction bisecting two blade wedge faces."""
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangle_indices, dtype=np.int32).reshape(-1, 3)

    def face_direction(edge_ids: tuple[int, int]) -> np.ndarray:
        if edge_ids[0] == edge_ids[1]:
            raise ValueError("blade wedge edge must contain two distinct vertices")
        edge_set = set(edge_ids)
        edge = points[edge_ids[1]] - points[edge_ids[0]]
        edge_length = np.linalg.norm(edge)
        if edge_length == 0.0:
            raise ValueError(f"edge {edge_ids} has zero length")
        edge /= edge_length
        midpoint = 0.5 * (points[edge_ids[0]] + points[edge_ids[1]])
        for triangle in triangles:
            if edge_set.issubset(map(int, triangle)):
                opposite = next(
                    int(vertex) for vertex in triangle if vertex not in edge_set
                )
                direction = points[opposite] - midpoint
                direction -= np.dot(direction, edge) * edge
                length = np.linalg.norm(direction)
                if length == 0.0:
                    raise ValueError(
                        f"edge {edge_ids} belongs to a degenerate triangle"
                    )
                return direction / length
        raise ValueError(f"edge {edge_ids} has no incident blade triangle")

    direction = face_direction(first_edge) + face_direction(second_edge)
    length = np.linalg.norm(direction)
    if length == 0.0:
        raise ValueError("blade wedge faces do not define a unique centerline")
    return np.asarray(direction / length, dtype=np.float32)


def blade_piece_contact_point(
    piece: RigidPieceMesh,
    edge: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the exact mesh point closest to a finite edge segment."""
    segment = np.asarray(edge, dtype=np.float64)
    triangles = np.asarray(piece.vertices, dtype=np.float64)[piece.faces]
    best_distance_sq = np.inf
    best_point = None
    for triangle in triangles:
        point, distance_sq = _segment_triangle_closest(segment, triangle)
        if distance_sq < best_distance_sq:
            best_distance_sq = distance_sq
            best_point = point
            if distance_sq <= 1.0e-20:
                break
    assert best_point is not None
    return np.asarray(best_point, dtype=np.float32), float(np.sqrt(best_distance_sq))


def _closest_point_on_triangle(point: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """Closest triangle point using the Voronoi-region tests from RTCD."""
    a, b, c = triangle
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denominator = 1.0 / (va + vb + vc)
    return a + ab * (vb * denominator) + ac * (vc * denominator)


def _segment_segment_closest(
    first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p, q = first[0], second[0]
    d1, d2, r = first[1] - p, second[1] - q, p - q
    a, e = np.dot(d1, d1), np.dot(d2, d2)
    b, c, f = np.dot(d1, d2), np.dot(d1, r), np.dot(d2, r)
    denominator = a * e - b * b
    s = (
        np.clip((b * f - c * e) / denominator, 0.0, 1.0)
        if abs(denominator) > 1.0e-15
        else 0.0
    )
    t = np.clip((b * s + f) / e, 0.0, 1.0)
    s = np.clip((b * t - c) / a, 0.0, 1.0)
    return p + s * d1, q + t * d2


def _segment_triangle_closest(
    segment: np.ndarray, triangle: np.ndarray
) -> tuple[np.ndarray, float]:
    direction = segment[1] - segment[0]
    edge1, edge2 = triangle[1] - triangle[0], triangle[2] - triangle[0]
    cross = np.cross(direction, edge2)
    determinant = np.dot(edge1, cross)
    if abs(determinant) > 1.0e-12:
        inverse = 1.0 / determinant
        offset = segment[0] - triangle[0]
        u = np.dot(offset, cross) * inverse
        v = np.dot(direction, np.cross(offset, edge1)) * inverse
        t = np.dot(edge2, np.cross(offset, edge1)) * inverse
        if 0.0 <= u <= 1.0 and 0.0 <= v and u + v <= 1.0 and 0.0 <= t <= 1.0:
            point = segment[0] + t * direction
            return point, 0.0
    candidates: list[tuple[float, np.ndarray]] = []
    for endpoint in segment:
        point = _closest_point_on_triangle(endpoint, triangle)
        candidates.append((float(np.dot(endpoint - point, endpoint - point)), point))
    for start, end in ((0, 1), (1, 2), (2, 0)):
        on_segment, on_triangle = _segment_segment_closest(
            segment, triangle[[start, end]]
        )
        delta = on_segment - on_triangle
        candidates.append((float(np.dot(delta, delta)), on_triangle))
    return min(candidates, key=lambda item: item[0])[1], min(
        candidates, key=lambda item: item[0]
    )[0]


def slice_piece_with_plane(
    piece: RigidPieceMesh,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    *,
    gap: float = 0.001,
) -> tuple[RigidPieceMesh, RigidPieceMesh] | None:
    """Cut a closed rigid piece into two capped meshes along an exact plane."""
    normal = np.asarray(plane_normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    origin = np.asarray(plane_origin, dtype=np.float64)
    vertices = np.asarray(piece.vertices, dtype=np.float64)
    signed = (vertices - origin) @ normal
    if signed.min() >= -1.0e-7 or signed.max() <= 1.0e-7:
        return None
    source = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(piece.faces, dtype=np.int64),
        process=False,
    )
    positive = trimesh.intersections.slice_mesh_plane(
        source, normal, origin, cap=True, engine="earcut"
    )
    negative = trimesh.intersections.slice_mesh_plane(
        source, -normal, origin, cap=True, engine="earcut"
    )
    if positive.is_empty or negative.is_empty:
        return None
    offset = normal * (0.5 * gap)

    def result(mesh: trimesh.Trimesh, translation: np.ndarray) -> RigidPieceMesh:
        mesh.remove_unreferenced_vertices()
        if not mesh.is_watertight:
            raise ValueError("planar rigid cut produced an open mesh")
        return RigidPieceMesh(
            vertices=np.asarray(mesh.vertices + translation, dtype=np.float32),
            faces=np.asarray(mesh.faces, dtype=np.int32),
            velocity=np.asarray(piece.velocity, dtype=np.float32),
        )

    return result(negative, -offset), result(positive, offset)
