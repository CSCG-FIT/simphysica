"""Forward kinematics against independent rigid transforms and Newton 1.4."""

import newton
import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from simphysica.solvers.kinematics import (
    prepare_chain_fk,
    prepare_point_jacobian,
)

# Hinge is the root; the fixed link and slider are its two children. Rotated
# attachment frames make a body-local versus joint-local axis error observable.
COM = np.array([[0.17, -0.08, 0.1], [-0.12, 0.11, 0.07], [0.08, 0.13, -0.14]])
PARENT = [-1, 0, 0]
AXIS = np.array([[0, 0.6, 0.8], [0, 0, 0], [-0.8, 0, 0.6]])


def _transform(xyz, rotvec):
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    matrix[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    return matrix


P = [
    _transform([0.2, -0.5, 1.2], [0.2, -0.35, 0.1]),
    _transform([0.4, 0.2, -0.1], [0, 0.3, -0.1]),
    _transform([-0.3, 0.2, 0.4], [0.4, -0.1, 0.15]),
]
C = [
    _transform([0.04, -0.12, 0.1], [0.12, 0.15, -0.2]),
    _transform([0.13, 0.21, -0.1], [0.3, 0, -0.2]),
    _transform([0.08, -0.13, 0.22], [-0.3, 0.04, 0.2]),
]


def _wp_pose(matrix):
    return wp.transform(matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat())


def _build(device, unsupported=False):
    builder = newton.ModelBuilder()
    joints = []
    for i, (parent, com) in enumerate(zip(PARENT, COM, strict=True)):
        child = builder.add_link(com=com, mass=1, inertia=np.eye(3), lock_inertia=True)
        frames = dict(parent_xform=_wp_pose(P[i]), child_xform=_wp_pose(C[i]))
        if i == 0:
            joint = builder.add_joint_revolute(
                parent, child, axis=wp.vec3(AXIS[i]), **frames
            )
        elif i == 1:
            joint = builder.add_joint_fixed(parent, child, **frames)
        elif unsupported:
            joint = builder.add_joint_ball(parent, child, **frames)
        else:
            joint = builder.add_joint_prismatic(
                parent, child, axis=wp.vec3(AXIS[i]), **frames
            )
        joints.append(joint)
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _world_matrices(q):
    motions = [
        _transform([0, 0, 0], AXIS[0] * q[0]),
        np.eye(4),
        _transform(AXIS[2] * q[1], [0, 0, 0]),
    ]
    transforms = []
    for i, parent in enumerate(PARENT):
        base = transforms[parent] if parent != -1 else np.eye(4)
        transforms.append(base @ P[i] @ motions[i] @ np.linalg.inv(C[i]))
    return np.stack(transforms)


def _oracle(q, qd):
    poses = _world_matrices(q)
    # Float64 centered differences of the independent FK give world COM
    # velocity and angular velocity, without using Newton's velocity recursion.
    h = 1e-5
    before, after = (_world_matrices(q + s * h * qd) for s in (-1, 1))
    d = (after - before) / (2 * h)
    v = d[:, :3, 3] + np.einsum("nij,nj->ni", d[:, :3, :3], COM)
    skew = d[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1)
    w = skew[:, [2, 0, 1], [1, 2, 0]]
    return poses, np.column_stack((v, w))


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_branched_chain_fk_and_com_twists(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA required for FK graph replay")
    model = _build(device)
    q, qd = wp.zeros_like(model.joint_q), wp.zeros_like(model.joint_qd)
    state, ref = model.state(), model.state()
    pointers = state.body_q.ptr, state.body_qd.ptr
    prepared = prepare_chain_fk(model)
    graph = None
    for k, (values, rates) in enumerate(
        [([0.73, -0.17], [1.1, -0.45]), ([-0.51, 0.24], [-0.7, 0.39])]
    ):
        values, rates = np.array(values), np.array(rates)
        q.assign(values.astype(np.float32))
        qd.assign(rates.astype(np.float32))
        if k == 0:
            prepare_chain_fk(model).eval(q, qd, state)
        elif graph is None:
            prepared.eval(q, qd, state)
        else:
            wp.capture_launch(graph)
        newton.eval_fk(model, q, qd, ref)
        assert pointers == (state.body_q.ptr, state.body_qd.ptr)
        poses, twist = _oracle(values, rates)
        # Four rigid transforms per joint in float32, compared to float64 FK.
        # Compare rotation matrices because q and -q denote the same pose.
        for measured in (state, ref):
            body = measured.body_q.numpy()
            np.testing.assert_allclose(
                body[:, :3], poses[:, :3, 3], atol=2e-6, rtol=2e-6
            )
            np.testing.assert_allclose(
                np.linalg.norm(body[:, 3:], axis=1), 1, atol=2e-6, rtol=0
            )
            np.testing.assert_allclose(
                Rotation.from_quat(body[:, 3:]).as_matrix(),
                poses[:, :3, :3],
                atol=2e-6,
                rtol=2e-6,
            )
            np.testing.assert_allclose(
                measured.body_qd.numpy(), twist, atol=2e-6, rtol=2e-6
            )
        if device != "cpu" and k == 0:
            with wp.ScopedCapture(device=device) as capture:
                prepared.eval(q, qd, state)
            graph = capture.graph


def _point_jacobian_oracle(q, body, local):
    # Differentiate the tool point and orientation in the world frame using
    # independent float64 matrix products; the lever arm is not the body COM.
    h = 1e-5
    point = np.r_[local, 1.0]
    rotation = _world_matrices(q)[body, :3, :3]
    cols = []
    for delta in h * np.eye(len(q)):
        plus, minus = (_world_matrices(q + d)[body] for d in (delta, -delta))
        derivative = (plus - minus) / (2 * h)
        skew = derivative[:3, :3] @ rotation.T
        cols.append(np.r_[derivative[:3] @ point, skew[2, 1], skew[0, 2], skew[1, 0]])
    return np.column_stack(cols)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_world_point_jacobian_of_branched_chain(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA required for Jacobian graph replay")
    model = _build(device)
    point = [0.31, -0.17, 0.23]
    fk = prepare_chain_fk(model)
    plans = [prepare_point_jacobian(model, body, point) for body in (1, 2)]
    outputs = [wp.empty((6, 2), dtype=float, device=device) for _ in plans]
    pointers = [out.ptr for out in outputs]
    state = model.state()
    q, qd = wp.zeros_like(model.joint_q), wp.zeros_like(model.joint_qd)

    def evaluate():
        fk.eval(q, qd, state)
        for plan, out in zip(plans, outputs, strict=True):
            plan.eval(state, out)

    graph = None
    for values in ([0.62, -0.13], [-0.41, 0.26], [0.24, 0.05]):
        q.assign(np.asarray(values, np.float32))
        for out in outputs:
            out.fill_(np.nan)
        if graph is None:
            evaluate()
        else:
            wp.capture_launch(graph)
        for body, out in zip((1, 2), outputs, strict=True):
            # Few float32 rotations/translations versus the float64 derivative.
            np.testing.assert_allclose(
                out.numpy(),
                _point_jacobian_oracle(np.asarray(values), body, point),
                atol=2e-6,
                rtol=2e-6,
            )
        np.testing.assert_array_equal(outputs[0].numpy()[:, 1], 0)  # sibling slider
        np.testing.assert_array_equal(outputs[1].numpy()[3:, 1], 0)  # pure translation
        assert [out.ptr for out in outputs] == pointers
        if device != "cpu" and graph is None:
            with wp.ScopedCapture(device=device) as capture:
                evaluate()
            graph = capture.graph


def test_point_jacobian_rejects_invalid_target_and_output_before_writing():
    model = _build("cpu")
    for invalid in (-1, model.body_count, "unknown-link"):
        with pytest.raises((TypeError, ValueError)):
            prepare_point_jacobian(model, invalid, [0, 0, 0])
    for point in ([0, 0], [0, np.nan, 0]):
        with pytest.raises(ValueError):
            prepare_point_jacobian(model, 1, point)
    plan = prepare_point_jacobian(model, 1, [0, 0, 0])
    out = wp.full((2, 6), 17.0, dtype=float, device="cpu")
    with pytest.raises(ValueError):
        plan.eval(model.state(), out)
    np.testing.assert_array_equal(out.numpy(), 17.0)


def test_unsupported_joint_rejected_before_any_state_mutation():
    model = _build("cpu", unsupported=True)
    state = model.state()
    before = [buf.numpy().copy() for buf in (state.body_q, state.body_qd)]
    with pytest.raises(ValueError, match="(?i)joint|ball|unsupported"):
        prepare_chain_fk(model).eval(model.joint_q, model.joint_qd, state)
    for buf, expected in zip((state.body_q, state.body_qd), before, strict=True):
        np.testing.assert_array_equal(buf.numpy(), expected)
