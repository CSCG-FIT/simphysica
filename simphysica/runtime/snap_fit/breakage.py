"""Clutch-capacity breakage model for one connected brick component.

A port of BrickSim's ``physx/breakage``, ``physx/osqp`` and
``physx/breakage_selector`` modules. Each connection segment ("clutch")
carries a linear axial force field and a linear in-plane force field over its
stud overlap (nine variables). Coplanar opposing faces carry unilateral
normal forces. Given the internal wrench every part must receive, three QP
stages find the least-squares feasible wrench (projection), the smallest
capacity overrun (relaxation), and the minimum-compliance force distribution
(optimization). A clutch whose friction capacity
``axial + |tangential| <= mu (F0 + radial)`` is exceeded has utilization
``>= 1``; the minimum cut through those clutches is broken.

Everything is expressed in the component root frame. Parts listed as fixed
(world-anchored) have no force balance rows: their support absorbs any load.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .qp import DenseQP, QPSettings
from .specs import BrickSpec, ConnectionSegment
from .topology import ConnectionKey

_COPLANAR_TOLERANCE = 1.0e-6
_INFINITY = 1.0e30


@dataclass(frozen=True)
class BreakageConfig:
    """BrickSim's default breakage thresholds (``BreakageThresholds``)."""

    enabled: bool = True
    contact_regularization: float = 0.1
    axial_compliance: float = 1.0
    radial_compliance: float = 1.0
    tangential_compliance: float = 1.0
    friction_coefficient: float = 0.2
    preload: float = 3.5
    """Clutch normal preload ``F0`` [N]."""
    cooldown: float = 0.05
    """Seconds after a topology change before the component may break [s]."""
    slack_fraction_warn: float = 0.1
    epsilon: float = 1.0e-4
    max_iterations: int = 10_000

    def __post_init__(self) -> None:
        for name in (
            "contact_regularization",
            "axial_compliance",
            "radial_compliance",
            "tangential_compliance",
            "friction_coefficient",
            "preload",
            "epsilon",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.cooldown) or self.cooldown < 0.0:
            raise ValueError("cooldown must be finite and non-negative")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")


@dataclass(frozen=True)
class BreakageSolution:
    utilization: np.ndarray
    """Per-clutch maximum capacity utilization, ordered like ``clutches``."""
    slack_fraction: float
    """``|b - b_projected| / |b|``: load no connection set can carry."""
    converged: bool


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _inverse_sqrt_spd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    largest = float(values.max())
    if not largest > 0.0:
        raise ValueError("clutch friction points are degenerate")
    values = np.maximum(values, 1e-12 * largest)
    return vectors @ np.diag(1.0 / np.sqrt(values)) @ vectors.T


class BreakageModel:
    """Linear system and QP stages for one component topology."""

    def __init__(
        self,
        parts: Sequence[BrickSpec],
        transforms: Mapping[int, np.ndarray],
        clutches: Sequence[tuple[ConnectionKey, ConnectionSegment]],
        *,
        fixed: frozenset[int] = frozenset(),
        config: BreakageConfig = BreakageConfig(),
    ) -> None:
        self.config = config
        self.members = tuple(sorted(transforms))
        self.clutches = tuple(key for key, _ in clutches)
        index = {part: row for row, part in enumerate(self.members)}
        self._index = index
        self._free_rows = np.array(
            [
                6 * index[part] + axis
                for part in self.members
                if part not in fixed
                for axis in range(6)
            ],
            dtype=np.int64,
        )

        masses = np.array([parts[part].mass for part in self.members])
        coms = np.array(
            [
                transforms[part][:3, :3] @ parts[part].com + transforms[part][:3, 3]
                for part in self.members
            ]
        )
        total_mass = float(masses.sum())
        weighted = coms.T @ masses
        spread = (
            np.sum(masses * np.sum(coms**2, axis=1)) - weighted @ weighted / total_mass
        )
        self.characteristic_length = max(
            math.sqrt(max(spread / total_mass, 0.0)), 1.0e-3
        )
        inv_length = 1.0 / self.characteristic_length

        face_columns: list[np.ndarray] = []
        for first_row, first in enumerate(self.members):
            for second in self.members[first_row + 1 :]:
                for vertex, normal in _face_contacts(
                    parts[first], transforms[first], parts[second], transforms[second]
                ):
                    column = np.zeros(6 * len(self.members))
                    r_first = vertex - coms[index[first]]
                    r_second = vertex - coms[index[second]]
                    column[6 * index[first] : 6 * index[first] + 3] = -normal
                    column[6 * index[first] + 3 : 6 * index[first] + 6] = (
                        -np.cross(r_first, normal) * inv_length
                    )
                    column[6 * index[second] : 6 * index[second] + 3] = normal
                    column[6 * index[second] + 3 : 6 * index[second] + 6] = (
                        np.cross(r_second, normal) * inv_length
                    )
                    face_columns.append(column)
        num_faces = len(face_columns)
        num_vars = num_faces + 9 * len(self.clutches)
        self.num_face_vertices = num_faces

        A = np.zeros((6 * len(self.members), num_vars))
        Q = np.zeros((num_vars, num_vars))
        G_rows: list[np.ndarray] = []
        H_rows: list[np.ndarray] = []
        V_rows: list[np.ndarray] = []
        self._capacities: list[np.ndarray] = []
        self._capacity_clutch: list[int] = []
        self._whiten: list[np.ndarray] = []

        for vertex_index, column in enumerate(face_columns):
            A[:, vertex_index] = column
            Q[vertex_index, vertex_index] = config.contact_regularization
            row = np.zeros(num_vars)
            row[vertex_index] = 1.0
            G_rows.append(row)

        mu, preload = config.friction_coefficient, config.preload
        for clutch_index, (key, segment) in enumerate(clutches):
            stud_part, hole_part = key
            stud, hole = parts[stud_part], parts[hole_part]
            overlap = segment.overlap(stud, hole)
            centroid = transforms[stud_part] @ segment.local_transform(stud, overlap)
            rotation, origin = centroid[:3, :3], centroid[:3, 3]
            n_hat = rotation[:, 2]
            com_stud = coms[index[stud_part]]
            com_hole = coms[index[hole_part]]

            A_stud = np.zeros((6, 9))
            A_hole = np.zeros((6, 9))
            Q_k = np.zeros((9, 9))
            sum_p = np.zeros(2)
            sum_pp = np.zeros((2, 2))
            points = segment.friction_points(stud, hole, overlap)
            for point in points:
                n_local = np.array([point.normal[0], point.normal[1], 0.0])
                t_local = np.array([-point.normal[1], point.normal[0], 0.0])
                n_f = rotation @ n_local
                t_f = rotation @ t_local
                x_f = (
                    rotation @ np.array([point.point[0], point.point[1], 0.0]) + origin
                )
                phi = np.array([1.0, point.point[0], point.point[1]])
                F = np.zeros((3, 9))
                F[:, 0:3] = np.outer(n_hat, phi)
                F[:, 3:6] = (
                    np.outer(n_f, phi) * n_local[0] + np.outer(t_f, phi) * t_local[0]
                )
                F[:, 6:9] = (
                    np.outer(n_f, phi) * n_local[1] + np.outer(t_f, phi) * t_local[1]
                )
                A_stud[0:3] += F
                A_hole[0:3] -= F
                A_stud[3:6] += _skew(x_f - com_stud) @ F
                A_hole[3:6] -= _skew(x_f - com_hole) @ F
                k_radial = np.concatenate([n_local[0] * phi, n_local[1] * phi])
                k_tangent = np.concatenate([t_local[0] * phi, t_local[1] * phi])
                Q_k[0:3, 0:3] += np.outer(phi, phi) * config.axial_compliance
                Q_k[3:9, 3:9] += np.outer(k_radial, k_radial) * config.radial_compliance
                Q_k[3:9, 3:9] += (
                    np.outer(k_tangent, k_tangent) * config.tangential_compliance
                )
                sum_p += point.point
                sum_pp += np.outer(point.point, point.point)

            mean = sum_p / len(points)
            whiten = _inverse_sqrt_spd(sum_pp / len(points) - np.outer(mean, mean))
            self._whiten.append(whiten)
            for start in (1, 4, 7):
                A_stud[:, start : start + 2] = A_stud[:, start : start + 2] @ whiten
                A_hole[:, start : start + 2] = A_hole[:, start : start + 2] @ whiten
            A_stud[3:6] *= inv_length
            A_hole[3:6] *= inv_length
            S = np.eye(9)
            for start in (1, 4, 7):
                S[start : start + 2, start : start + 2] = whiten
            Q_k = S.T @ Q_k @ S

            column = num_faces + 9 * clutch_index
            A[6 * index[stud_part] : 6 * index[stud_part] + 6, column : column + 9] += (
                A_stud
            )
            A[6 * index[hole_part] : 6 * index[hole_part] + 6, column : column + 9] += (
                A_hole
            )
            Q[column : column + 9, column : column + 9] += Q_k

            for point in segment.friction_points_hull(stud, hole, overlap):
                phi = np.array([1.0, point.point[0], point.point[1]])
                g_row = np.zeros(num_vars)
                g_row[column : column + 3] = phi
                g_row[column + 1 : column + 3] = g_row[column + 1 : column + 3] @ whiten
                G_rows.append(g_row)
                n_u, n_v = point.normal
                base = np.concatenate(
                    [phi / (mu * preload), -n_u * phi / preload, -n_v * phi / preload]
                )
                tangent = np.concatenate([np.zeros(3), -n_v * phi, n_u * phi]) / (
                    mu * preload
                )
                for capacity in (base + tangent, base - tangent):
                    self._capacities.append(capacity)
                    self._capacity_clutch.append(clutch_index)
                    h = capacity.copy()
                    for start in (1, 4, 7):
                        h[start : start + 2] = whiten.T @ h[start : start + 2]
                    h_row = np.zeros(num_vars)
                    h_row[column : column + 9] = h
                    H_rows.append(h_row)
                    v_row = np.zeros(len(self.clutches))
                    v_row[clutch_index] = 1.0
                    V_rows.append(v_row)

        self._A = A[self._free_rows]
        self._G = np.array(G_rows).reshape(-1, num_vars)
        self._H = np.array(H_rows).reshape(-1, num_vars)
        self._V = np.array(V_rows).reshape(-1, len(self.clutches))
        self._num_vars = num_vars
        self._build_stages(Q)
        self._warm: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _build_stages(self, Q: np.ndarray) -> None:
        nx, me = self._num_vars, self._A.shape[0]
        mi, mh, nv = self._G.shape[0], self._H.shape[0], self._V.shape[1]
        settings = QPSettings(
            eps_abs=self.config.epsilon,
            eps_rel=self.config.epsilon,
            max_iter=self.config.max_iterations,
        )
        P = np.zeros((nx + me, nx + me))
        P[nx:, nx:] = np.eye(me)
        C = np.zeros((me + mi, nx + me))
        C[:me, :nx] = self._A
        C[:me, nx:] = -np.eye(me)
        C[me:, :nx] = self._G
        self._projection = DenseQP(P, C, settings)

        P = np.zeros((nx + nv, nx + nv))
        P[:nx, :nx] = 1.0e-4 * np.eye(nx)
        P[nx:, nx:] = np.eye(nv)
        C = np.zeros((me + mi + mh + nv, nx + nv))
        C[:me, :nx] = self._A
        C[me : me + mi, :nx] = self._G
        C[me + mi : me + mi + mh, :nx] = self._H
        C[me + mi : me + mi + mh, nx:] = -self._V
        C[me + mi + mh :, nx:] = np.eye(nv)
        self._relaxation = DenseQP(P, C, settings)

        C = np.vstack([self._A, self._G, self._H])
        self._optimization = DenseQP(
            0.5 * (Q + Q.T),
            C,
            QPSettings(
                eps_abs=settings.eps_abs,
                eps_rel=settings.eps_rel,
                max_iter=settings.max_iter,
                rho=1.0,
            ),
        )

    def _solve(self, name: str, qp: DenseQP, q, lower, upper):
        x0, y0 = self._warm.get(name, (None, None))
        result = qp.solve(q, lower, upper, x0=x0, y0=y0)
        self._warm[name] = (result.x, result.y)
        return result

    def solve(self, internal_wrench: np.ndarray) -> BreakageSolution:
        """Distribute each part's internal wrench over clutches and faces.

        ``internal_wrench`` has shape ``[len(members), 6]``: the force [N]
        and torque about the part's centre of mass [N m] that the rest of the
        component exerts on it, in the component root frame.
        """

        wrench = np.asarray(internal_wrench, dtype=float)
        if wrench.shape != (len(self.members), 6):
            raise ValueError("internal wrench must have shape [parts, 6]")
        scaled = wrench.copy()
        scaled[:, 3:] /= self.characteristic_length
        b = scaled.reshape(-1)[self._free_rows]
        nx, me = self._num_vars, b.size
        mi, mh, nv = self._G.shape[0], self._H.shape[0], self._V.shape[1]
        eps = self.config.epsilon

        projection = self._solve(
            "projection",
            self._projection,
            np.concatenate([np.zeros(nx), -b]),
            np.zeros(me + mi),
            np.concatenate([np.zeros(me), np.full(mi, _INFINITY)]),
        )
        b_projected = self._A @ projection.x[:nx]
        slack = float(np.linalg.norm(b - b_projected)) / max(
            float(np.linalg.norm(b)), 1e-9
        )

        relaxation = self._solve(
            "relaxation",
            self._relaxation,
            np.zeros(nx + nv),
            np.concatenate(
                [b_projected, np.full(mi, -eps), np.full(mh, -_INFINITY), np.zeros(nv)]
            ),
            np.concatenate(
                [
                    b_projected,
                    np.full(mi, _INFINITY),
                    np.full(mh, 1.0 - eps),
                    np.full(nv, _INFINITY),
                ]
            ),
        )
        # BrickSim passes the relaxation's ``v`` straight on. ADMM meets the
        # capacity rows only to its relative tolerance, which can leave the
        # optimization stage infeasible by that margin. Re-deriving each
        # clutch's overrun from the relaxed forces (plus ``eps``) keeps the
        # optimization stage feasible without changing utilizations.
        overrun = np.maximum(relaxation.x[nx:], 0.0)
        if mh:
            excess = self._H @ relaxation.x[:nx] - 1.0 + eps
            for row, clutch_index in enumerate(self._capacity_clutch):
                overrun[clutch_index] = max(overrun[clutch_index], excess[row])
            overrun = np.maximum(overrun, 0.0)

        optimization = self._solve(
            "optimization",
            self._optimization,
            np.zeros(nx),
            np.concatenate([b_projected, np.full(mi, -eps), np.full(mh, -_INFINITY)]),
            np.concatenate(
                [b_projected, np.full(mi, _INFINITY), 1.0 + self._V @ overrun]
            ),
        )
        converged = (
            projection.converged and relaxation.converged and optimization.converged
        )
        x = optimization.x.copy()
        utilization = np.full(len(self.clutches), -1.0)
        for clutch_index, whiten in enumerate(self._whiten):
            start = self.num_face_vertices + 9 * clutch_index
            for offset in (1, 4, 7):
                x[start + offset : start + offset + 2] = (
                    whiten @ x[start + offset : start + offset + 2]
                )
        for capacity, clutch_index in zip(self._capacities, self._capacity_clutch):
            start = self.num_face_vertices + 9 * clutch_index
            variables = x[start : start + 9]
            used = float(capacity[:3] @ variables[:3])
            available = 1.0 - float(capacity[3:] @ variables[3:])
            value = max(used / available, 0.0) if available > 0.0 else 1.0e6
            utilization[clutch_index] = max(utilization[clutch_index], value)
        return BreakageSolution(
            utilization=utilization, slack_fraction=slack, converged=converged
        )


def _face_contacts(first: BrickSpec, first_pose, second: BrickSpec, second_pose):
    """Vertices and ``first``'s outward normal of coplanar opposing faces."""

    contacts = []
    for face_a in first.faces:
        normal_a = first_pose[:3, :3] @ face_a.normal
        center_a = first_pose[:3, :3] @ face_a.center + first_pose[:3, 3]
        axis_u = first_pose[:3, :3] @ face_a.axis_u
        axis_v = first_pose[:3, :3] @ face_a.axis_v
        for face_b in second.faces:
            normal_b = second_pose[:3, :3] @ face_b.normal
            if normal_a @ normal_b > -1.0 + 1.0e-9:
                continue
            center_b = second_pose[:3, :3] @ face_b.center + second_pose[:3, 3]
            if abs(normal_a @ (center_b - center_a)) > _COPLANAR_TOLERANCE:
                continue
            corners = []
            for su in (-1.0, 1.0):
                for sv in (-1.0, 1.0):
                    corner = (
                        center_b
                        + su * face_b.half_u * (second_pose[:3, :3] @ face_b.axis_u)
                        + sv * face_b.half_v * (second_pose[:3, :3] @ face_b.axis_v)
                    )
                    corners.append(
                        ((corner - center_a) @ axis_u, (corner - center_a) @ axis_v)
                    )
            corners = np.array(corners)
            u0 = max(-face_a.half_u, corners[:, 0].min())
            u1 = min(face_a.half_u, corners[:, 0].max())
            v0 = max(-face_a.half_v, corners[:, 1].min())
            v1 = min(face_a.half_v, corners[:, 1].max())
            if (u1 - u0) * (v1 - v0) < 1.0e-12 or u1 <= u0 or v1 <= v0:
                continue
            for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
                contacts.append((center_a + u * axis_u + v * axis_v, normal_a))
    return contacts


def select_connections_to_break(
    clutches: Sequence[ConnectionKey], utilization: np.ndarray
) -> list[ConnectionKey]:
    """BrickSim's minimum cut through the overloaded clutches.

    Clutches below capacity contract their parts into super-nodes. Among the
    super-edges carrying the global maximum utilization, the smallest
    unit-capacity cut between its endpoints is broken in full.
    """

    parent: dict[int, int] = {}

    def find(part: int) -> int:
        parent.setdefault(part, part)
        while parent[part] != part:
            parent[part] = parent[parent[part]]
            part = parent[part]
        return part

    for (stud, hole), value in zip(clutches, utilization):
        find(stud)
        find(hole)
        if value < 1.0:
            parent[find(stud)] = find(hole)

    edges: dict[tuple[int, int], list] = {}
    global_max = -1.0
    for key, value in zip(clutches, utilization):
        if value < 1.0:
            continue
        u, v = find(key[0]), find(key[1])
        if u == v:
            continue
        edge = edges.setdefault((min(u, v), max(u, v)), [0, -1.0, []])
        edge[0] += 1
        edge[1] = max(edge[1], float(value))
        edge[2].append(key)
        global_max = max(global_max, float(value))
    if not edges or global_max < 1.0:
        return []

    best_value, best_side = None, None
    for (u, v), (_, max_value, _) in edges.items():
        if max_value != global_max:
            continue
        value, side = _min_cut(edges, u, v)
        if best_value is None or value < best_value:
            best_value, best_side = value, side
    return [
        key
        for (u, v), (_, _, keys) in edges.items()
        if (u in best_side) != (v in best_side)
        for key in keys
    ]


def _min_cut(edges, source: int, sink: int) -> tuple[int, set[int]]:
    residual: dict[tuple[int, int], int] = {}
    adjacency: dict[int, set[int]] = {}
    for (u, v), (capacity, _, _) in edges.items():
        residual[(u, v)] = residual.get((u, v), 0) + capacity
        residual[(v, u)] = residual.get((v, u), 0) + capacity
        adjacency.setdefault(u, set()).add(v)
        adjacency.setdefault(v, set()).add(u)
    flow = 0
    while True:
        previous = {source: source}
        queue = deque([source])
        while queue and sink not in previous:
            node = queue.popleft()
            for other in sorted(adjacency[node]):
                if other not in previous and residual[(node, other)] > 0:
                    previous[other] = node
                    queue.append(other)
        if sink not in previous:
            return flow, set(previous)
        bottleneck = None
        node = sink
        while node != source:
            capacity = residual[(previous[node], node)]
            bottleneck = capacity if bottleneck is None else min(bottleneck, capacity)
            node = previous[node]
        node = sink
        while node != source:
            residual[(previous[node], node)] -= bottleneck
            residual[(node, previous[node])] += bottleneck
            node = previous[node]
        flow += bottleneck
