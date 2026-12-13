"""Structured data returned by :mod:`simphysica.runtime`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass(frozen=True)
class PoseBatch:
    """Body poses in Newton's native ``xyzw`` quaternion convention."""

    position: np.ndarray
    orientation: np.ndarray
    body_ids: np.ndarray
    env_ids: np.ndarray


@dataclass(frozen=True)
class BodyStateBatch:
    """Rigid body state with shape ``[E, N, ...]``."""

    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    body_ids: np.ndarray
    env_ids: np.ndarray
    parent_wrench: np.ndarray | None = None


@dataclass(frozen=True)
class JointStateBatch:
    """Generalized 1-DoF joint state with shape ``[E, J]``."""

    position: np.ndarray
    velocity: np.ndarray
    joint_ids: np.ndarray
    env_ids: np.ndarray


@dataclass(frozen=True)
class DeviceContactBuffers:
    """Borrowed, read-only fixed-capacity contact buffers on the model device.

    No host transfer or synchronization. ``count`` is an int32 device scalar;
    only ``min(count[0], capacity)`` entries are valid. Shape IDs are int32
    (-1 means world), forces are float32 world-space [force, torque] in N/Nm.
    Arrays are overwritten by stepping/reset; do not modify or retain them
    across collision-storage reallocation. Consumers must check overflow.
    """

    count: wp.array
    shape0: wp.array
    shape1: wp.array
    force: wp.array | None
    capacity: int


@dataclass(frozen=True)
class ContactBatch:
    """Active rigid contacts from the most recent collision pass."""

    shape0: np.ndarray
    shape1: np.ndarray
    point0: np.ndarray
    point1: np.ndarray
    normal: np.ndarray
    env_ids: np.ndarray
    force: np.ndarray | None = None

    @property
    def count(self) -> int:
        return int(self.shape0.shape[0])


@dataclass(frozen=True)
class ParticleStateBatch:
    """Deformable particle state with shape ``[E, P, 3]``."""

    position: np.ndarray
    velocity: np.ndarray
    particle_ids: np.ndarray
    env_ids: np.ndarray


@dataclass(frozen=True)
class StateSnapshot:
    """Portable copy of physical and control state used for reset."""

    env_ids: np.ndarray
    body_indices: np.ndarray
    joint_position_indices: np.ndarray
    joint_velocity_indices: np.ndarray
    body_q: np.ndarray
    body_qd: np.ndarray
    joint_q: np.ndarray
    joint_qd: np.ndarray
    particle_indices: np.ndarray
    particle_q: np.ndarray
    particle_qd: np.ndarray
    joint_target_position_indices: np.ndarray
    joint_target_position: np.ndarray | None
    joint_target_velocity: np.ndarray | None
    joint_force: np.ndarray | None
    joint_act: np.ndarray | None
    time: float
    frame: int


@dataclass(frozen=True)
class EnvironmentDiagnostic:
    """One environment's integrity result for the latest physics frame."""

    env_id: int
    frame: int
    stable: bool
    issues: tuple[str, ...]
    max_abs_position: float
    max_linear_speed: float
    max_angular_speed: float
    max_joint_limit_violation: float
