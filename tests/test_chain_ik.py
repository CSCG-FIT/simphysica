"""Grounded-chain IK: analytic fixtures and Newton 1.4 LM at identical budgets."""

import newton
import numpy as np
import pytest
import warp as wp
from newton import ik

from simphysica.solvers.chain_ik import ChainIK

OFFSET = (0.25, 0.0, 0.125)
POSITION_WEIGHT = 2.0
# Float32 FK, residuals and normal-equation solves on a 2-DoF system. These
# bounds are for joint coordinates, not application pose acceptance criteria.
PARITY_ATOL = 3e-6
PARITY_RTOL = 1e-5


def _target(angle, slide):
    # Hinge and slide are coaxial. The fixed joint and tool contribute 0.75 m
    # of lever arm. This oracle does not use either solver's FK or Jacobian.
    return (
        np.array([0.75 * np.cos(angle), 0.75 * np.sin(angle), OFFSET[2] + slide]),
        np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)]),
    )


@pytest.fixture(scope="module")
def solvers():
    builder = newton.ModelBuilder()
    links = [
        builder.add_link(mass=1, inertia=np.eye(3), lock_inertia=True) for _ in range(3)
    ]
    builder.add_articulation(
        [
            builder.add_joint_revolute(
                -1, links[0], axis=wp.vec3(0, 0, 1), limit_lower=-2, limit_upper=2
            ),
            builder.add_joint_prismatic(
                links[0],
                links[1],
                axis=wp.vec3(0, 0, 1),
                limit_lower=-0.25,
                limit_upper=0.25,
            ),
            builder.add_joint_fixed(
                links[1],
                links[2],
                parent_xform=wp.transform((0.5, 0, 0), wp.quat_identity()),
            ),
        ]
    )
    return _make_solvers(builder.finalize(device="cpu"), links[2])


def _make_solvers(model, body):
    candidate = ChainIK(
        model, body, OFFSET, position_weight=POSITION_WEIGHT, rotation_weight=1.0
    )
    p = wp.zeros(1, dtype=wp.vec3, device="cpu")
    r = wp.zeros(1, dtype=wp.vec4, device="cpu")
    reference = ik.IKSolver(
        model=model,
        n_problems=1,
        objectives=[
            ik.IKObjectivePosition(
                link_index=body,
                link_offset=wp.vec3(*OFFSET),
                target_positions=p,
                weight=POSITION_WEIGHT,
            ),
            ik.IKObjectiveRotation(
                link_index=body,
                link_offset_rotation=wp.quat_identity(),
                target_rotations=r,
                weight=1.0,
            ),
            ik.IKObjectiveJointLimit(model.joint_limit_lower, model.joint_limit_upper),
        ],
        lambda_initial=0.1,
        jacobian_mode=ik.IKJacobianType.ANALYTIC,
    )

    def upstream(seed, pos, quat, iterations):
        p.assign(np.asarray(pos, np.float32)[None])
        r.assign(np.asarray(quat, np.float32)[None])
        q = wp.array(np.asarray(seed, np.float32)[None], dtype=float, device="cpu")
        reference.step(q, q, iterations=iterations)
        return q.numpy()[0].copy()

    return candidate, upstream


def test_analytic_first_update_and_damping_reset(solvers):
    chain, upstream = solvers
    seed = np.zeros(2, np.float32)
    pos, quat = _target(0, 0.125)
    # Pure translation: dq = w^2 * dz / (w^2 + lambda); the orientation
    # and hinge columns are orthogonal to the single nonzero residual.
    expected = [0, POSITION_WEIGHT**2 * 0.125 / (POSITION_WEIGHT**2 + 0.1)]
    first = chain.solve(seed, pos, quat, 1)
    assert first.shape == (2,) and first.dtype == np.float32
    np.testing.assert_allclose(first, expected, rtol=4e-7, atol=2e-8)
    np.testing.assert_allclose(
        upstream(seed, pos, quat, 1), expected, rtol=4e-7, atol=2e-8
    )
    preserved = first.copy()
    p2, r2 = _target(-0.6, -0.2)
    chain.solve(seed, p2, r2, 5)
    np.testing.assert_array_equal(first, preserved)
    np.testing.assert_array_equal(chain.solve(seed, pos, quat, 1), preserved)
    np.testing.assert_array_equal(seed, [0, 0])


@pytest.mark.parametrize("angle,slide", [(0.8, 0.19), (0.0003, -0.0002), (-0.45, 0.5)])
def test_fixed_iteration_trajectory_and_quaternion_sign(solvers, angle, slide):
    chain, upstream = solvers
    seed = np.zeros(2, np.float32)
    pos, quat = _target(angle, slide)
    for budget in (1, 2, 4, 12):
        q = chain.solve(seed, pos, quat, budget)
        np.testing.assert_allclose(
            q,
            upstream(seed, pos, quat, budget),
            rtol=PARITY_RTOL,
            atol=PARITY_ATOL,
            err_msg=f"budget={budget}",
        )
        np.testing.assert_allclose(
            chain.solve(seed, pos, -quat, budget), q, atol=2e-7, rtol=0
        )
    if abs(slide) <= 0.25:
        # End configuration is analytically unique on the chosen bounded hinge.
        np.testing.assert_allclose(q, [angle, slide], atol=3e-6, rtol=0)
    else:
        # The 1.4 objective is a soft penalty, not a hard clip. Stationary z
        # balances w_p^2*(z-target) against w_l^2*(z-upper), w_l=0.1.
        balanced = (POSITION_WEIGHT**2 * slide + 0.1**2 * 0.25) / (
            POSITION_WEIGHT**2 + 0.1**2
        )
        np.testing.assert_allclose(q[1], balanced, atol=3e-6, rtol=0)


def test_rank_deficient_collinear_sliders_share_the_update():
    builder = newton.ModelBuilder()
    links = [
        builder.add_link(mass=1, inertia=np.eye(3), lock_inertia=True) for _ in range(2)
    ]
    joints = [
        builder.add_joint_prismatic(parent, child, axis=wp.vec3(0, 0, 1))
        for parent, child in zip([-1, links[0]], links, strict=True)
    ]
    builder.add_articulation(joints)
    chain, upstream = _make_solvers(builder.finalize(device="cpu"), links[1])
    seed = np.zeros(2, np.float32)
    target = np.asarray(OFFSET) + [0, 0, 0.125]
    quat = [0, 0, 0, 1]
    # Two equal columns give one nonzero singular value: the LM solution
    # has equal coordinates despite rank(J^T J) = 1.
    expected = np.full(2, POSITION_WEIGHT**2 * 0.125 / (2 * POSITION_WEIGHT**2 + 0.1))
    for q in (chain.solve(seed, target, quat, 1), upstream(seed, target, quat, 1)):
        np.testing.assert_allclose(q, expected, rtol=PARITY_RTOL, atol=PARITY_ATOL)


@pytest.mark.parametrize("radial_error", [0.0, 0.5])
def test_stationary_solution_for_zero_or_unattainable_radial_residual(
    solvers, radial_error
):
    chain, upstream = solvers
    seed = np.zeros(2, np.float32)
    pos, quat = _target(*seed)
    pos[0] += radial_error
    # A radial error has zero projection on every active column at q=0.
    # LM must remain stationary, not return a nonfinite step or perturb the arm.
    np.testing.assert_array_equal(chain.solve(seed, pos, quat, 8), seed)
    np.testing.assert_array_equal(upstream(seed, pos, quat, 8), seed)
