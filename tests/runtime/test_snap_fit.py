"""Snap-fit geometry, topology and breakage model (CPU, no simulation).

Reference values come from BrickSim (arXiv:2603.16853, MIT-licensed source):
standard brick dimensions, measured masses, the friction-point layout and the
per-point clutch capacity ``mu * F0``.
"""

import math

import numpy as np
import pytest

from simphysica.runtime.snap_fit import (
    DUPLO,
    BreakageModel,
    BrickSpec,
    BrickTopology,
    ConnectionSegment,
    InconsistentConnectionError,
    measure_connection,
)
from simphysica.runtime.snap_fit.breakage import select_connections_to_break
from simphysica.runtime.snap_fit.qp import DenseQP
from simphysica.runtime.snap_fit.specs import inverse, pose_to_matrix, yaw_matrix


def test_standard_brick_dimensions_and_mass():
    brick = BrickSpec(2, 4)
    assert brick.size_x == pytest.approx(0.016)
    assert brick.size_y == pytest.approx(0.032)
    assert brick.body_height == pytest.approx(0.0096)
    assert brick.mass == pytest.approx(0.00216)
    # Plates use BrickSim's fitted formula.
    assert BrickSpec(2, 4, 1).mass == pytest.approx(
        (0.10937 * 8 + 0.05671 * 6 - 0.02207) / 1000
    )
    duplo = BrickSpec(2, 4, 3, system=DUPLO)
    assert duplo.size_y == pytest.approx(0.064)
    assert duplo.mass == pytest.approx(0.00216 * 8)


def test_seated_transform_places_hole_plane_on_stud_plane():
    plate, brick = BrickSpec(4, 4, 1), BrickSpec(2, 2)
    segment = ConnectionSegment((1, 2), 0)
    pose = segment.part_transform(plate, brick)
    # The hole grid's minimum corner lands on stud cell (1, 2).
    expected_center = (-0.016 + 0.008 + 0.008, -0.016 + 0.016 + 0.008)
    assert pose[:2, 3] == pytest.approx(expected_center)
    assert pose[2, 3] == pytest.approx(plate.body_height)

    rotated = ConnectionSegment((3, 0), 1)
    assert rotated.overlap(plate, BrickSpec(1, 2)).size == (2, 1)


def test_measure_connection_recovers_perturbed_segment():
    stud, hole = BrickSpec(4, 4, 1), BrickSpec(2, 4)
    segment = ConnectionSegment((1, 0), 1)
    seated = segment.part_transform(stud, hole)
    lifted = pose_to_matrix(
        (0.0007, -0.0004, stud.system.stud_height + 0.001), (0, 0, 0, 1)
    )
    tilt = np.eye(4)
    tilt[:3, :3] = yaw_matrix(0) @ _rotation_x(math.radians(2.0))
    yaw = np.eye(4)
    yaw[:3, :3] = _rotation_z(math.radians(3.0))
    measured = lifted @ seated @ yaw @ tilt
    metrics = measure_connection(stud, hole, measured)
    assert metrics["segment"] == segment
    assert metrics["gap"] > 0.0
    assert metrics["tilt"] == pytest.approx(math.radians(2.0), abs=1e-6)
    assert metrics["yaw_error"] == pytest.approx(math.radians(3.0), abs=1e-3)
    assert metrics["grid_error"] < 0.002


def test_friction_points_follow_bricksim_layout():
    brick = BrickSpec(2, 4)
    aligned = ConnectionSegment((0, 0), 0)
    overlap = aligned.overlap(brick, brick)
    # Two-wide holes: 8 overlapped studs on the outline, 3 wall/tube points each.
    assert len(aligned.friction_points(brick, brick, overlap)) == 24
    single = ConnectionSegment((0, 3), 0)
    small = BrickSpec(1, 2)
    single_overlap = single.overlap(brick, small)
    assert single_overlap.size == (1, 1)
    points = single.friction_points(brick, small, single_overlap)
    assert len(points) == 4
    for point in points:
        assert np.linalg.norm(point.normal) == pytest.approx(1.0)
    hull = aligned.friction_points_hull(brick, brick, overlap)
    assert 4 <= len(hull) <= 12


def test_topology_components_and_consistency():
    plate, brick = BrickSpec(8, 8, 1), BrickSpec(2, 2)
    topology = BrickTopology([plate, brick, brick, BrickSpec(2, 4)])
    topology.connect((0, 1), ConnectionSegment((0, 0), 0))
    topology.connect((0, 2), ConnectionSegment((2, 0), 0))
    assert topology.component(3) == [3]
    assert topology.component(1) == [0, 1, 2]
    # A 90-degree 2x4 bridges both 2x2 supports; its grid runs toward -x.
    topology.connect((1, 3), ConnectionSegment((4, 0), 1))
    seated_on_second = topology.relative_transform(2, 3)
    expected = ConnectionSegment((2, 0), 1).part_transform(brick, BrickSpec(2, 4))
    assert seated_on_second == pytest.approx(expected, abs=1e-12)
    topology.connect((2, 3), ConnectionSegment((2, 0), 1))
    with pytest.raises(InconsistentConnectionError):
        topology.connect((2, 3), ConnectionSegment((1, 1), 0))
    tree = topology.spanning_tree(0)
    assert len(tree) == 3
    topology.disconnect((1, 3))
    assert topology.component(3) == [0, 1, 2, 3]
    topology.disconnect((2, 3))
    assert topology.component(3) == [3]


def test_dense_qp_matches_scipy_reference():
    scipy_optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(7)
    n, equalities, inequalities = 20, 5, 15
    basis = rng.normal(size=(n, n))
    P = basis @ basis.T + 0.1 * np.eye(n)
    q = rng.normal(size=n)
    A = rng.normal(size=(equalities, n))
    feasible = rng.normal(size=n)
    b = A @ feasible
    G = rng.normal(size=(inequalities, n))
    h = G @ feasible + rng.uniform(0.0, 1.0, inequalities)
    result = DenseQP(P, np.vstack([A, G])).solve(
        q,
        np.concatenate([b, np.full(inequalities, -np.inf)]),
        np.concatenate([b, h]),
    )
    reference = scipy_optimize.minimize(
        lambda x: 0.5 * x @ P @ x + q @ x,
        feasible,
        jac=lambda x: P @ x + q,
        constraints=[
            {"type": "eq", "fun": lambda x: A @ x - b, "jac": lambda x: A},
            {"type": "ineq", "fun": lambda x: h - G @ x, "jac": lambda x: -G},
        ],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    assert result.converged
    objective = 0.5 * result.x @ P @ result.x + q @ result.x
    # OSQP-style termination uses 1e-4 absolute/relative residual tolerances.
    assert objective == pytest.approx(reference.fun, rel=1e-3)
    assert np.max(np.abs(A @ result.x - b)) < 1e-3


def _plate_and_brick_model():
    plate, brick = BrickSpec(2, 4, 1), BrickSpec(2, 4)
    segment = ConnectionSegment((0, 0), 0)
    transforms = {0: np.eye(4), 1: segment.part_transform(plate, brick)}
    return BreakageModel(
        [plate, brick], transforms, [((0, 1), segment)], fixed=frozenset({0})
    )


def test_axial_pull_off_matches_friction_point_capacity():
    model = _plate_and_brick_model()
    # Pure axial pull: every one of the 24 friction points carries mu * F0.
    capacity = 24 * 0.2 * 3.5

    def utilization(pull: float) -> float:
        wrench = np.zeros((2, 6))
        # The clutch must pull the brick down against the external pull.
        wrench[1, 2] = -pull
        solution = model.solve(wrench)
        assert solution.converged
        assert solution.slack_fraction < 1e-3
        return float(solution.utilization[0])

    assert utilization(0.5 * capacity) == pytest.approx(0.5, rel=0.02)
    assert utilization(1.1 * capacity) == pytest.approx(1.1, rel=0.02)
    assert utilization(3.0 * capacity) == pytest.approx(3.0, rel=0.02)


def test_compression_is_carried_by_faces_without_utilization():
    model = _plate_and_brick_model()
    wrench = np.zeros((2, 6))
    wrench[1, 2] = 50.0  # the plate pushes the brick up (it is pressed down)
    solution = model.solve(wrench)
    assert solution.converged
    assert solution.utilization[0] == pytest.approx(0.0, abs=1e-3)


def test_breakage_selects_minimum_cut_through_overloaded_clutches():
    # Chain 0-1-2 with a parallel pair of clutches between 1 and 2.
    clutches = [(0, 1), (1, 2), (2, 1)]
    assert select_connections_to_break(clutches, np.array([0.5, 0.9, 0.9])) == []
    assert select_connections_to_break(clutches, np.array([1.2, 1.1, 1.1])) == [(0, 1)]
    broken = select_connections_to_break(clutches, np.array([0.2, 1.3, 1.0]))
    assert sorted(broken) == [(1, 2), (2, 1)]


def _rotation_x(angle: float) -> np.ndarray:
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])


def _rotation_z(angle: float) -> np.ndarray:
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def test_inverse_round_trip():
    pose = pose_to_matrix((0.1, -0.2, 0.3), (0.1, 0.2, 0.3, 0.9))
    assert inverse(pose) @ pose == pytest.approx(np.eye(4), abs=1e-12)
