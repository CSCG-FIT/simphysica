"""Runtime integrity checks."""

from __future__ import annotations

import numpy as np

from .types import EnvironmentDiagnostic


class SimulationDivergedError(RuntimeError):
    """Raised when runtime state or solver capacity is unsafe to continue."""


def check_state_finite(state, *, frame: int) -> None:
    """Validate the primary body and joint state arrays."""

    for name in (
        "body_q",
        "body_qd",
        "joint_q",
        "joint_qd",
        "particle_q",
        "particle_qd",
    ):
        value = getattr(state, name, None)
        if value is None:
            continue
        host = value.numpy()
        if not np.isfinite(host).all():
            bad = np.argwhere(~np.isfinite(host))
            first = tuple(int(index) for index in bad[0])
            raise SimulationDivergedError(
                f"non-finite {name} at frame {frame}, index {first}"
            )


def inspect_environment_states(
    model,
    state,
    *,
    num_envs: int,
    env_origins: np.ndarray,
    frame: int,
    max_abs_position: float,
    max_linear_speed: float,
    max_angular_speed: float,
    max_joint_limit_violation: float,
) -> tuple[EnvironmentDiagnostic, ...]:
    """Inspect independent Newton worlds without throwing on the first failure."""

    body_q = _state_array(state.body_q, (0, 7))
    body_qd = _state_array(state.body_qd, (0, 6))
    joint_q = _state_array(state.joint_q, (0,))
    body_world = _world_ids(
        getattr(model, "body_world", None), model.body_count, num_envs
    )
    joint_world = _world_ids(
        getattr(model, "joint_world", None), model.joint_count, num_envs
    )
    particle_q = _state_array(state.particle_q, (0, 3))
    particle_qd = _state_array(state.particle_qd, (0, 3))
    particle_world = _world_ids(
        getattr(model, "particle_world", None), model.particle_count, num_envs
    )
    q_start = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
    result = []

    for env_id in range(num_envs):
        issues: list[str] = []
        body_ids = np.flatnonzero(body_world == env_id)
        env_body_q = body_q[body_ids]
        env_body_qd = body_qd[body_ids]
        particle_ids = np.flatnonzero(particle_world == env_id)
        env_particle_q = particle_q[particle_ids]
        env_particle_qd = particle_qd[particle_ids]
        for name, values in (("body_q", env_body_q), ("body_qd", env_body_qd)):
            if not np.isfinite(values).all():
                issues.append(f"non_finite_{name}")
        for name, values in (
            ("particle_q", env_particle_q),
            ("particle_qd", env_particle_qd),
        ):
            if not np.isfinite(values).all():
                issues.append(f"non_finite_{name}")

        position = (
            env_body_q[:, :3] - env_origins[env_id]
            if body_ids.size
            else np.empty((0, 3))
        )
        particle_position = (
            env_particle_q - env_origins[env_id]
            if particle_ids.size
            else np.empty((0, 3))
        )
        max_position = max(
            _finite_max_abs(position), _finite_max_abs(particle_position)
        )
        max_linear = max(
            _finite_max_norm(env_body_qd[:, :3]),
            _finite_max_norm(env_particle_qd),
        )
        max_angular = _finite_max_norm(env_body_qd[:, 3:])
        if max_position > max_abs_position:
            issues.append("body_position_out_of_bounds")
        if max_linear > max_linear_speed:
            issues.append("linear_speed_out_of_bounds")
        if max_angular > max_angular_speed:
            issues.append("angular_speed_out_of_bounds")

        max_joint_violation = 0.0
        for joint_id in np.flatnonzero(joint_world == env_id):
            q_count = int(q_start[joint_id + 1] - q_start[joint_id])
            qd_count = int(qd_start[joint_id + 1] - qd_start[joint_id])
            if q_count != 1 or qd_count != 1:
                continue
            q_id = int(q_start[joint_id])
            qd_id = int(qd_start[joint_id])
            value = float(joint_q[q_id])
            if not np.isfinite(value):
                if "non_finite_joint_q" not in issues:
                    issues.append("non_finite_joint_q")
                continue
            violation = max(
                float(lower[qd_id]) - value, value - float(upper[qd_id]), 0.0
            )
            max_joint_violation = max(max_joint_violation, violation)
        if max_joint_violation > max_joint_limit_violation:
            issues.append("joint_limit_violation")

        result.append(
            EnvironmentDiagnostic(
                env_id=env_id,
                frame=frame,
                stable=not issues,
                issues=tuple(issues),
                max_abs_position=max_position,
                max_linear_speed=max_linear,
                max_angular_speed=max_angular,
                max_joint_limit_violation=max_joint_violation,
            )
        )
    return tuple(result)


def _world_ids(array, count: int, num_envs: int) -> np.ndarray:
    if num_envs == 1 or array is None:
        return np.zeros(count, dtype=np.int32)
    return np.asarray(array.numpy(), dtype=np.int32)


def _state_array(array, empty_shape: tuple[int, ...]) -> np.ndarray:
    if array is None:
        return np.empty(empty_shape, dtype=np.float32)
    return np.asarray(array.numpy(), dtype=np.float32)


def _finite_max_abs(values: np.ndarray) -> float:
    finite = np.abs(values[np.isfinite(values)])
    return 0.0 if finite.size == 0 else float(finite.max())


def _finite_max_norm(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    rows = values[np.isfinite(values).all(axis=-1)]
    return 0.0 if rows.size == 0 else float(np.linalg.norm(rows, axis=-1).max())
