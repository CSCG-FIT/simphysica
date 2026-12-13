# SPDX-License-Identifier: Apache-2.0
"""Single-problem CPU pose IK for a grounded fixed/hinge/slider articulation.

Analytic IK objectives and Levenberg-Marquardt optimizer.
(Copyright 2025 The Newton Developers, Apache-2.0). Newton model buffers supply
geometry and limits only. FK, the Jacobian and LM iteration are solver-owned.
"""

import operator
from functools import lru_cache

import numpy as np
import warp as wp

from .kinematics import _ik_world_poses, _relative_joint_poses, prepare_point_jacobian


@lru_cache(maxsize=16)
def _normal_step(n):
    rows = n + 6

    @wp.kernel(module="unique", enable_backward=False)
    def solve(
        j: wp.array2d[float],
        r: wp.array2d[float],
        lam: float,
        delta: wp.array[float],
        predicted: wp.array[float],
    ):
        a = wp.tile_load(j, shape=(rows, n))
        e = wp.tile_load(r, shape=(rows, 1))
        at = wp.tile_transpose(a)
        h = wp.tile_zeros(shape=(n, n), dtype=float)
        wp.tile_matmul(at, a, h)
        regularizer = wp.tile_zeros(shape=n, dtype=float)
        for i in range(n):
            regularizer[i] = lam
        h_reg = wp.tile_diag_add(h, regularizer)
        gcol = wp.tile_zeros(shape=(n, 1), dtype=float)
        wp.tile_matmul(at, e, gcol)
        g = wp.tile_zeros(shape=n, dtype=float)
        for i in range(n):
            g[i] = gcol[i, 0]
        step = wp.tile_cholesky_solve(wp.tile_cholesky(h_reg), wp.tile_map(wp.neg, g))
        wp.tile_store(delta, step)
        scaled = wp.tile_zeros(shape=n, dtype=float)
        for i in range(n):
            scaled[i] = lam * step[i]
        terms = wp.tile_map(wp.mul, step, wp.tile_map(wp.sub, scaled, g))
        predicted[0] = 0.5 * wp.tile_sum(terms)[0]

    return solve


@wp.kernel
def _pose_error(
    poses: wp.array[wp.transform],
    body: int,
    offset: wp.vec3,
    target: wp.vec3,
    orientation: wp.quat,
    wp_pos: float,
    wp_rot: float,
    residual: wp.array[float],
):
    pose = poses[body]
    linear = target - wp.transform_point(pose, offset)
    current = wp.transform_get_rotation(pose)
    error = current * wp.quat_inverse(orientation)
    if wp.dot(current, orientation) < 0.0:
        error = -error
    v = wp.vec3(error[0], error[1], error[2])
    length = wp.length(v)
    angular = 2.0 * v
    if length > 1.0e-8:
        angular = (v / length) * (2.0 * wp.atan2(length, error[3]))
    for i in range(3):
        residual[i] = wp_pos * linear[i]
        residual[3 + i] = wp_rot * angular[i]


def _vector(value, size, name):
    a = np.asarray(value, dtype=np.float32)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} requires {size} finite coordinates")
    return a


class ChainIK:
    """CPU workspace for repeated LM solves; use one instance per caller/thread.

    Position is metres in world space. Orientation is a unit xyzw quaternion
    for the body itself (identity local rotation). Limits are soft objectives,
    not bounds on the seed, proposal or result. A result is not a reachability
    decision; qualification belongs to the caller.
    """

    def __init__(
        self,
        model,
        body_index,
        local_point,
        *,
        position_weight=1.0,
        rotation_weight=1.0,
    ):
        if not model.device.is_cpu:
            raise ValueError("ChainIK requires a CPU model")
        self._model = model
        self._point = prepare_point_jacobian(model, body_index, local_point)
        self._weights = _vector([position_weight, rotation_weight], 2, "weights")
        self._body = int(body_index)
        self._offset = wp.vec3(*local_point)
        self._n = model.joint_dof_count
        self._q = wp.empty_like(model.joint_q)
        parents = model.joint_parent.numpy()
        incoming = {b: j for j, b in enumerate(model.joint_child.numpy())}
        self._parents = wp.array(
            [incoming.get(p, -1) for p in parents], dtype=int, device="cpu"
        )
        self._relative = wp.empty_like(model.joint_X_p)
        self._state = model.state()
        self._geom = wp.empty((6, self._n), dtype=float, device=model.device)
        self._r = wp.empty(6 + self._n, dtype=float, device=model.device)
        # Host views of CPU Warp buffers; retained for this fixed topology.
        self._geom_np = self._geom.numpy()
        self._r_np = self._r.numpy()
        self._q_np = self._q.numpy()
        self._lo = model.joint_limit_lower.numpy()
        self._hi = model.joint_limit_upper.numpy()
        self._j = np.zeros((6 + self._n, self._n), dtype=np.float32)
        self._idx = np.arange(self._n)
        self._j_buf = wp.array(self._j, dtype=float, device="cpu", copy=False)
        self._r_current = wp.empty((6 + self._n, 1), dtype=float, device="cpu")
        self._delta = wp.empty_like(self._q)
        self._pred = wp.empty(1, dtype=float, device="cpu")

    def _residual(self, q, position, rotation):
        self._q_np[:] = q
        m = self._model
        wp.launch(
            _relative_joint_poses,
            m.joint_count,
            inputs=[
                m.joint_type,
                m.joint_axis,
                m.joint_q_start,
                self._q,
                m.joint_X_p,
                m.joint_X_c,
            ],
            outputs=[self._relative],
            device="cpu",
        )
        wp.launch(
            _ik_world_poses,
            m.joint_count,
            inputs=[self._parents, m.joint_child, self._relative],
            outputs=[self._state.body_q],
            device="cpu",
        )
        wp.launch(
            _pose_error,
            1,
            inputs=[
                self._state.body_q,
                self._body,
                self._offset,
                position,
                rotation,
                *self._weights,
            ],
            outputs=[self._r],
            device="cpu",
        )
        bounded = self._hi - self._lo <= np.float32(9.9e5)
        self._r_np[6:] = np.where(
            bounded, np.maximum(q - self._hi, 0) + np.maximum(self._lo - q, 0), 0
        ) * np.float32(0.1)
        return self._r_np

    def solve(self, seed, target_position, target_quaternion, iterations):
        """Run exactly the requested LM budget and return an owned float32 vector."""
        q = _vector(seed, self._n, "seed").copy()
        position = wp.vec3(*_vector(target_position, 3, "target_position"))
        quat = _vector(target_quaternion, 4, "target_quaternion")
        if abs(np.linalg.norm(quat) - 1) > 1e-5:
            raise ValueError("target_quaternion must be unit length")
        rotation = wp.quat(*quat)
        budget = operator.index(iterations)
        if budget < 0:
            raise ValueError("iterations must be nonnegative")
        damping = np.float32(0.1)
        idx = self._idx
        j = self._j
        r = self._r_current.numpy().reshape(-1)
        r[:] = self._residual(q, position, rotation)
        for _ in range(budget):
            # The analytic LM reference retains the last trial's FK workspace
            # after rejection; only accepted coordinates and residuals advance.
            cost = r @ r
            self._point._eval(self._state, self._geom, True)
            j[:3] = -self._weights[0] * self._geom_np[:3]
            j[3:6] = self._weights[1] * self._geom_np[3:]
            # The analytic limit Jacobian is active exactly AT either bound.
            j[6 + idx, idx] = np.where(
                q >= self._hi, 0.1, np.where(q <= self._lo, -0.1, 0)
            )
            j[
                6 + idx[self._hi - self._lo > 9.9e5], idx[self._hi - self._lo > 9.9e5]
            ] = 0
            wp.launch_tiled(
                _normal_step(self._n),
                dim=1,
                inputs=[self._j_buf, self._r_current, damping],
                outputs=[self._delta, self._pred],
                block_dim=32,
                device="cpu",
            )
            predicted = self._pred.numpy()[0]
            trial = q + self._delta.numpy()
            r_trial = self._residual(trial, position, rotation)
            ratio = (cost - r_trial @ r_trial) / (predicted + np.float32(1e-8))
            if ratio >= np.float32(1e-3):
                q = trial
                r[:] = r_trial
                damping *= np.float32(0.5)
            else:
                damping = np.clip(
                    damping * np.float32(2), np.float32(1e-5), np.float32(1e10)
                )
        return q
