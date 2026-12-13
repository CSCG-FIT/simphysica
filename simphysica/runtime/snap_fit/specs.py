"""Stud-and-tube brick geometry, interfaces and connection segments.

This is a port of BrickSim's ``core/specs``, ``core/connections`` and
``core/mass`` modules (https://github.com/intelligent-control-lab/BrickSim,
MIT license). Transforms are ``4x4`` float64 homogeneous matrices in meters.
A part's origin is the centre of its bottom face with ``+z`` pointing through
the studs; all parts of one assembly share that up axis and differ only by a
C4 yaw, so every overlap computation stays on an integer stud grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class BrickSystem:
    """Grid dimensions of one brick family [m].

    ``LEGO`` matches BrickSim. ``DUPLO`` doubles the pitch and brick height of
    LEGO bricks; its stud diameter follows the published 9.4 mm size.
    """

    unit_length: float = 0.008
    plate_height: float = 0.0032
    stud_diameter: float = 0.0048
    stud_height: float = 0.0017

    def __post_init__(self) -> None:
        for name in ("unit_length", "plate_height", "stud_diameter", "stud_height"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.stud_diameter >= self.unit_length:
            raise ValueError("stud_diameter must be smaller than unit_length")


LEGO = BrickSystem()
DUPLO = BrickSystem(
    unit_length=0.016,
    plate_height=0.0064,
    stud_diameter=0.0094,
    stud_height=0.0045,
)

# Measured masses of standard LEGO bricks (three plates tall) [kg].
_REAL_LEGO_BRICK_MASS = {
    (1, 1): 0.00043,
    (1, 2): 0.00081,
    (1, 4): 0.00157,
    (1, 6): 0.00228,
    (1, 8): 0.00303,
    (2, 2): 0.00115,
    (2, 4): 0.00216,
    (2, 6): 0.00323,
}


def lego_mass(length: int, width: int, height: int) -> float:
    """BrickSim's measured or fitted LEGO part mass [kg]."""

    if height == 3:
        key = tuple(sorted((length, width)))
        if key in _REAL_LEGO_BRICK_MASS:
            return _REAL_LEGO_BRICK_MASS[key]
    bricks, plates = divmod(height, 3)
    area = length * width
    perimeter = length + width
    m_brick = 0.1523 * area + 0.2498 * perimeter - 0.2485
    m_plate = 0.10937 * area + 0.05671 * perimeter - 0.02207
    return (bricks * m_brick + plates * m_plate) / 1000.0


# ---------------------------------------------------------------------------
# Transform helpers (float64, xyzw quaternions at the Newton boundary)


def transform(rotation: np.ndarray | None = None, translation=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def inverse(matrix: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    rotation = matrix[:3, :3]
    result[:3, :3] = rotation.T
    result[:3, 3] = -rotation.T @ matrix[:3, 3]
    return result


def quat_xyzw_to_matrix(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("quaternion must be non-zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_xyzw(rotation: np.ndarray) -> np.ndarray:
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        quat = [
            (m[2, 1] - m[1, 2]) * s,
            (m[0, 2] - m[2, 0]) * s,
            (m[1, 0] - m[0, 1]) * s,
            0.25 / s,
        ]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        quat = [
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[2, 1] - m[1, 2]) / s,
        ]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        quat = [
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
            (m[0, 2] - m[2, 0]) / s,
        ]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        quat = [
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
            (m[1, 0] - m[0, 1]) / s,
        ]
    quat = np.asarray(quat)
    return quat / np.linalg.norm(quat)


def pose_to_matrix(position, quat_xyzw) -> np.ndarray:
    return transform(quat_xyzw_to_matrix(quat_xyzw), np.asarray(position, float))


def matrix_to_pose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return matrix[:3, 3].copy(), matrix_to_quat_xyzw(matrix[:3, :3])


def yaw_matrix(yaw_c4: int) -> np.ndarray:
    """Rotation by ``yaw_c4 * 90`` degrees about ``+z``."""

    cos, sin = ((1, 0), (0, 1), (-1, 0), (0, -1))[yaw_c4 % 4]
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def c4_rotate(yaw_c4: int, vector):
    x, y = vector
    return ((x, y), (-y, x), (-x, -y), (y, -x))[yaw_c4 % 4]


# ---------------------------------------------------------------------------
# Parts


@dataclass(frozen=True)
class InterfaceSpec:
    """A rectangular stud or hole grid of ``length x width`` cells.

    The pose places the grid's minimum corner in the part frame. Stud
    interfaces point ``+z`` out of the part; hole interfaces point ``+z``
    into it, so a seated connection has both interface frames coincident up
    to a C4 yaw and an integer grid offset.
    """

    kind: Literal["stud", "hole"]
    length: int
    width: int
    pose: np.ndarray = field(compare=False, repr=False)


@dataclass(frozen=True)
class FaceSpec:
    """An outward-facing rectangle in the part frame."""

    center: np.ndarray = field(compare=False)
    normal: np.ndarray = field(compare=False)
    axis_u: np.ndarray = field(compare=False)
    axis_v: np.ndarray = field(compare=False)
    half_u: float
    half_v: float


@dataclass(frozen=True)
class BrickSpec:
    """A rectangular stud brick or plate.

    ``length`` and ``width`` count studs; ``height`` counts plates, so a
    standard brick has ``height=3``. ``mass`` defaults to BrickSim's LEGO
    values, scaled by volume for other brick systems.
    """

    length: int
    width: int
    height: int = 3
    system: BrickSystem = LEGO
    mass_override: float | None = None

    def __post_init__(self) -> None:
        if self.length <= 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("brick length, width and height must be positive")
        if self.mass_override is not None and not (
            math.isfinite(self.mass_override) and self.mass_override > 0.0
        ):
            raise ValueError("mass_override must be finite and positive")

    @property
    def size_x(self) -> float:
        return self.length * self.system.unit_length

    @property
    def size_y(self) -> float:
        return self.width * self.system.unit_length

    @property
    def body_height(self) -> float:
        return self.height * self.system.plate_height

    @property
    def mass(self) -> float:
        if self.mass_override is not None:
            return self.mass_override
        scale = (self.system.unit_length / LEGO.unit_length) ** 2 * (
            self.system.plate_height / LEGO.plate_height
        )
        return lego_mass(self.length, self.width, self.height) * scale

    @property
    def com(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.5 * self.body_height])

    @property
    def inertia(self) -> np.ndarray:
        """Solid-box inertia about the centre of mass [kg m^2]."""

        x, y, z = self.size_x, self.size_y, self.body_height
        return (self.mass / 12.0) * np.diag(
            [y * y + z * z, x * x + z * z, x * x + y * y]
        )

    @property
    def hole(self) -> InterfaceSpec:
        corner = (-0.5 * self.size_x, -0.5 * self.size_y, 0.0)
        return InterfaceSpec("hole", self.length, self.width, transform(None, corner))

    @property
    def stud(self) -> InterfaceSpec:
        corner = (-0.5 * self.size_x, -0.5 * self.size_y, self.body_height)
        return InterfaceSpec("stud", self.length, self.width, transform(None, corner))

    @property
    def faces(self) -> tuple[FaceSpec, ...]:
        hx, hy, h = 0.5 * self.size_x, 0.5 * self.size_y, self.body_height
        ex, ey, ez = np.eye(3)
        return (
            FaceSpec(np.array([hx, 0.0, 0.5 * h]), ex, ey, ez, hy, 0.5 * h),
            FaceSpec(np.array([-hx, 0.0, 0.5 * h]), -ex, ey, ez, hy, 0.5 * h),
            FaceSpec(np.array([0.0, hy, 0.5 * h]), ey, ex, ez, hx, 0.5 * h),
            FaceSpec(np.array([0.0, -hy, 0.5 * h]), -ey, ex, ez, hx, 0.5 * h),
            FaceSpec(np.array([0.0, 0.0, h]), ez, ex, ey, hx, hy),
            FaceSpec(np.array([0.0, 0.0, 0.0]), -ez, ex, ey, hx, hy),
        )


# ---------------------------------------------------------------------------
# Connections


@dataclass(frozen=True)
class ConnectionOverlap:
    """Integer stud-grid rectangles, all in the stud interface's grid."""

    hole_start: tuple[int, int]
    hole_end: tuple[int, int]
    start: tuple[int, int]
    end: tuple[int, int]

    @property
    def size(self) -> tuple[int, int]:
        return (
            max(self.end[0] - self.start[0], 0),
            max(self.end[1] - self.start[1], 0),
        )

    @property
    def valid(self) -> bool:
        return self.size[0] > 0 and self.size[1] > 0

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * np.array(
            [self.start[0] + self.end[0], self.start[1] + self.end[1]], dtype=float
        )


@dataclass(frozen=True)
class FrictionPoint:
    """A stud/tube contact point and its inward radial normal.

    Both vectors live in the connection frame: origin at the overlap
    midpoint, axes of the stud interface.
    """

    point: np.ndarray = field(compare=False)
    normal: np.ndarray = field(compare=False)


@dataclass(frozen=True)
class ConnectionSegment:
    """Hole-grid origin ``offset`` and ``yaw_c4`` in the stud-interface grid."""

    offset: tuple[int, int]
    yaw_c4: int

    def interface_transform(self, system: BrickSystem) -> np.ndarray:
        return transform(
            yaw_matrix(self.yaw_c4),
            (
                self.offset[0] * system.unit_length,
                self.offset[1] * system.unit_length,
                0.0,
            ),
        )

    def part_transform(self, stud: BrickSpec, hole: BrickSpec) -> np.ndarray:
        """Seated pose of the hole part in the stud part frame."""

        return (
            stud.stud.pose
            @ self.interface_transform(stud.system)
            @ inverse(hole.hole.pose)
        )

    def overlap(self, stud: BrickSpec, hole: BrickSpec) -> ConnectionOverlap:
        hole_min = self.offset
        extent = c4_rotate(self.yaw_c4, (hole.length, hole.width))
        hole_max = (hole_min[0] + extent[0], hole_min[1] + extent[1])
        hole_start = (min(hole_min[0], hole_max[0]), min(hole_min[1], hole_max[1]))
        hole_end = (max(hole_min[0], hole_max[0]), max(hole_min[1], hole_max[1]))
        return ConnectionOverlap(
            hole_start=hole_start,
            hole_end=hole_end,
            start=(max(0, hole_start[0]), max(0, hole_start[1])),
            end=(min(stud.length, hole_end[0]), min(stud.width, hole_end[1])),
        )

    def local_transform(
        self, stud: BrickSpec, overlap: ConnectionOverlap
    ) -> np.ndarray:
        """Connection frame in the stud part frame."""

        mid = overlap.mid * stud.system.unit_length
        return stud.stud.pose @ transform(None, (mid[0], mid[1], 0.0))

    def friction_points(
        self, stud: BrickSpec, hole: BrickSpec, overlap: ConnectionOverlap
    ) -> list[FrictionPoint]:
        points: list[FrictionPoint] = []
        for i in range(overlap.start[0], overlap.end[0]):
            for j in range(overlap.start[1], overlap.end[1]):
                points.extend(_stud_points(stud.system, hole, overlap, i, j))
        return points

    def friction_points_hull(
        self, stud: BrickSpec, hole: BrickSpec, overlap: ConnectionOverlap
    ) -> list[FrictionPoint]:
        if not overlap.valid:
            return []
        corners = [(overlap.start[0], overlap.start[1])]
        if overlap.size[0] > 1:
            corners.append((overlap.end[0] - 1, overlap.start[1]))
        if overlap.size[1] > 1:
            corners.append((overlap.start[0], overlap.end[1] - 1))
        if overlap.size[0] > 1 and overlap.size[1] > 1:
            corners.append((overlap.end[0] - 1, overlap.end[1] - 1))
        points = [
            point
            for i, j in corners
            for point in _stud_points(stud.system, hole, overlap, i, j)
        ]
        return _convex_hull(points)


def _stud_points(
    system: BrickSystem,
    hole: BrickSpec,
    overlap: ConnectionOverlap,
    i: int,
    j: int,
) -> list[FrictionPoint]:
    radius = 0.5 * system.stud_diameter
    diagonal = radius / math.sqrt(2.0)
    center = (np.array([i + 0.5, j + 0.5]) - overlap.mid) * system.unit_length
    first_x = i == overlap.hole_start[0]
    last_x = i == overlap.hole_end[0] - 1
    first_y = j == overlap.hole_start[1]
    last_y = j == overlap.hole_end[1] - 1
    r, d = radius, diagonal
    if hole.length == 1 or hole.width == 1:
        offsets = ((r, 0), (0, r), (-r, 0), (0, -r))
    elif first_x and first_y:
        offsets = ((-r, 0), (0, -r), (d, d))
    elif first_x and last_y:
        offsets = ((0, r), (-r, 0), (d, -d))
    elif last_x and first_y:
        offsets = ((0, -r), (r, 0), (-d, d))
    elif last_x and last_y:
        offsets = ((r, 0), (0, r), (-d, -d))
    elif first_x:
        offsets = ((-r, 0), (d, -d), (d, d))
    elif last_x:
        offsets = ((r, 0), (-d, d), (-d, -d))
    elif first_y:
        offsets = ((0, -r), (d, d), (-d, d))
    elif last_y:
        offsets = ((0, r), (-d, -d), (d, -d))
    else:
        offsets = ((d, d), (-d, d), (-d, -d), (d, -d))
    points = []
    for x, y in offsets:
        normal = -np.array([x, y], dtype=float)
        points.append(
            FrictionPoint(center + np.array([x, y]), normal / np.linalg.norm(normal))
        )
    return points


def _convex_hull(points: list[FrictionPoint]) -> list[FrictionPoint]:
    """Andrew's monotone chain, dropping collinear points like BrickSim."""

    ordered = sorted(points, key=lambda p: (p.point[0], p.point[1]))

    def cross(o, a, b) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    hull: list[FrictionPoint] = []
    for point in ordered:
        while (
            len(hull) >= 2 and cross(hull[-2].point, hull[-1].point, point.point) <= 0
        ):
            hull.pop()
        hull.append(point)
    lower = len(hull)
    for point in reversed(ordered):
        while (
            len(hull) > lower
            and cross(hull[-2].point, hull[-1].point, point.point) <= 0
        ):
            hull.pop()
        hull.append(point)
    if len(hull) > 1:
        hull.pop()
    return hull


def measure_connection(
    stud: BrickSpec,
    hole: BrickSpec,
    stud_to_hole: np.ndarray,
) -> dict[str, float | ConnectionSegment]:
    """Measure how far a stud/hole pair is from its nearest grid connection.

    ``stud_to_hole`` is the measured pose of the hole part in the stud part
    frame. The result holds the rounded ``segment`` and BrickSim's attach
    metrics: ``gap`` (hole plane above the stud tips [m]), ``tilt`` [rad],
    ``yaw_error`` [rad] and ``grid_error`` [m].
    """

    if stud.system != hole.system:
        raise ValueError("stud and hole parts must use the same brick system")
    relative = inverse(stud.stud.pose) @ stud_to_hole @ hole.hole.pose
    z_axis = relative[:3, 2]
    x_axis = relative[:3, 0]
    translation = relative[:3, 3]
    tilt = math.atan2(math.hypot(z_axis[0], z_axis[1]), z_axis[2])
    yaw = math.atan2(x_axis[1], x_axis[0])
    yaw_c4 = int(round(yaw / (0.5 * math.pi))) % 4
    yaw_error = math.remainder(yaw - yaw_c4 * 0.5 * math.pi, 2.0 * math.pi)
    grid = translation[:2] / stud.system.unit_length
    offset = np.rint(grid)
    grid_error = float(np.linalg.norm(grid - offset)) * stud.system.unit_length
    segment = ConnectionSegment((int(offset[0]), int(offset[1])), yaw_c4)
    return {
        "segment": segment,
        "gap": float(translation[2] - stud.system.stud_height),
        "tilt": tilt,
        "yaw_error": abs(yaw_error),
        "grid_error": grid_error,
    }
