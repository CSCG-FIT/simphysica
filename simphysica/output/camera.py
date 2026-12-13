"""Named camera data and mount handling shared by viewer backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CameraId = int


class CameraCapabilityError(RuntimeError):
    """Raised when a viewer cannot provide a requested camera capability."""


@dataclass(frozen=True)
class CameraSpec:
    """Backend-independent pinhole camera description.

    Poses use meters and Newton-native ``xyzw`` quaternions. ``position`` and
    ``orientation`` are relative to the environment origin for fixed cameras,
    or relative to ``mount_body_ids`` for link-mounted cameras.
    """

    name: str
    width: int
    height: int
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    vertical_fov_degrees: float = 45.0
    near: float = 0.01
    far: float = 1000.0
    outputs: tuple[str, ...] = ("rgb",)
    mount_body_ids: tuple[int, ...] | None = None
    intrinsics: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("camera name must not be empty")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera resolution must be positive")
        if len(self.position) != 3 or len(self.orientation) != 4:
            raise ValueError("camera pose must contain position[3] and orientation[4]")
        if not 0.0 < self.vertical_fov_degrees < 180.0:
            raise ValueError("vertical_fov_degrees must be in (0, 180)")
        if (
            not np.isfinite([self.near, self.far]).all()
            or self.near <= 0.0
            or self.far <= self.near
        ):
            raise ValueError("camera clipping range must satisfy 0 < near < far")
        if not self.outputs or any(
            output not in {"rgb", "depth", "instance_id", "semantic_id"}
            for output in self.outputs
        ):
            raise ValueError(
                "camera outputs must use rgb, depth, instance_id, or semantic_id"
            )
        if self.intrinsics is not None and len(self.intrinsics) != 9:
            raise ValueError("explicit camera intrinsics must contain 9 values")
        if self.intrinsics is not None:
            intrinsics = np.asarray(self.intrinsics, dtype=np.float64).reshape(3, 3)
            if (
                not np.isfinite(intrinsics).all()
                or intrinsics[0, 0] <= 0.0
                or intrinsics[1, 1] <= 0.0
            ):
                raise ValueError("camera focal lengths must be finite and positive")
        orientation = np.asarray(self.orientation, dtype=np.float64)
        if not np.isfinite(orientation).all() or np.linalg.norm(orientation) == 0.0:
            raise ValueError("camera orientation must be a finite nonzero quaternion")


@dataclass(frozen=True)
class CameraBatch:
    """Synchronized camera images and calibration metadata."""

    rgb: np.ndarray | None
    depth: np.ndarray | None
    instance_id: np.ndarray | None
    semantic_id: np.ndarray | None
    semantic_labels: tuple[str, ...]
    camera_names: tuple[str, ...]
    env_ids: np.ndarray
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    physics_frame: int
    timestamp: float


def quaternion_multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product for arrays whose final dimension is ``xyzw``."""

    lx, ly, lz, lw = np.moveaxis(np.asarray(left), -1, 0)
    rx, ry, rz, rw = np.moveaxis(np.asarray(right), -1, 0)
    return np.stack(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        axis=-1,
    )


def quaternion_to_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(quaternion, -1, 0)
    matrix = np.empty((*quaternion.shape[:-1], 3, 3), dtype=np.float32)
    matrix[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[..., 0, 1] = 2.0 * (x * y - z * w)
    matrix[..., 0, 2] = 2.0 * (x * z + y * w)
    matrix[..., 1, 0] = 2.0 * (x * y + z * w)
    matrix[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[..., 1, 2] = 2.0 * (y * z - x * w)
    matrix[..., 2, 0] = 2.0 * (x * z - y * w)
    matrix[..., 2, 1] = 2.0 * (y * z + x * w)
    matrix[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrix


def quaternion_rotate_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return np.einsum(
        "...ij,...j->...i",
        quaternion_to_matrix_xyzw(quaternion),
        np.asarray(vector, dtype=np.float32),
    )


class CameraRegistry:
    """Own named camera configuration and resolve fixed/link mounts."""

    def __init__(self, num_envs: int, env_origins: np.ndarray) -> None:
        self.configure_environments(num_envs, env_origins)
        self._next_id = 0
        self._specs: dict[CameraId, CameraSpec] = {}
        self._ids_by_name: dict[str, CameraId] = {}
        self._local_pose: dict[CameraId, np.ndarray] = {}
        self._world_pose: dict[CameraId, np.ndarray] = {}

    def configure_environments(self, num_envs: int, env_origins: np.ndarray) -> None:
        origins = np.asarray(env_origins, dtype=np.float32)
        if num_envs <= 0 or origins.shape != (num_envs, 3):
            raise ValueError("env_origins must have shape [num_envs, 3]")
        if hasattr(self, "_specs") and self._specs and num_envs != self.num_envs:
            raise RuntimeError(
                "cannot change camera environment count after registration"
            )
        self.num_envs = num_envs
        self.env_origins = origins.copy()

    @property
    def camera_ids(self) -> tuple[CameraId, ...]:
        return tuple(self._specs)

    def add(self, spec: CameraSpec) -> CameraId:
        if spec.name in self._ids_by_name:
            raise ValueError(f"duplicate camera name: {spec.name}")
        if (
            spec.mount_body_ids is not None
            and len(spec.mount_body_ids) != self.num_envs
        ):
            raise ValueError("mount_body_ids must contain one body id per environment")
        camera_id = self._next_id
        self._next_id += 1
        self._specs[camera_id] = spec
        self._ids_by_name[spec.name] = camera_id
        pose = np.empty((self.num_envs, 7), dtype=np.float32)
        pose[:, :3] = np.asarray(spec.position, dtype=np.float32)
        orientation = np.asarray(spec.orientation, dtype=np.float32)
        orientation /= np.linalg.norm(orientation)
        pose[:, 3:] = orientation
        self._local_pose[camera_id] = pose
        self._world_pose[camera_id] = self._fixed_world_pose(pose)
        return camera_id

    def remove(self, camera: CameraId) -> None:
        spec = self.spec(camera)
        del self._ids_by_name[spec.name]
        del self._specs[camera]
        del self._local_pose[camera]
        del self._world_pose[camera]

    def spec(self, camera: CameraId) -> CameraSpec:
        try:
            return self._specs[int(camera)]
        except (KeyError, ValueError) as error:
            raise KeyError(f"unknown camera id: {camera}") from error

    def resolve(self, cameras: Sequence[CameraId] | None) -> tuple[CameraId, ...]:
        result = (
            self.camera_ids
            if cameras is None
            else tuple(int(value) for value in cameras)
        )
        if not result:
            raise ValueError("no cameras selected")
        for camera in result:
            self.spec(camera)
        if len(set(result)) != len(result):
            raise ValueError("camera selection must not contain duplicates")
        return result

    def env_selection(self, env_ids=None) -> np.ndarray:
        result = (
            np.arange(self.num_envs, dtype=np.int32)
            if env_ids is None
            else np.asarray(env_ids, dtype=np.int32).reshape(-1)
        )
        if result.size == 0 or np.unique(result).size != result.size:
            raise ValueError("env_ids must be nonempty and unique")
        if np.any(result < 0) or np.any(result >= self.num_envs):
            raise IndexError(f"env_ids must be in [0, {self.num_envs})")
        return result

    def set_local_pose(self, camera: CameraId, pose, env_ids=None) -> None:
        selected = self.env_selection(env_ids)
        values = np.asarray(pose, dtype=np.float32)
        if values.shape == (7,):
            values = np.broadcast_to(values, (selected.size, 7)).copy()
        if values.shape != (selected.size, 7):
            raise ValueError("camera pose must have shape [7] or [E, 7]")
        norms = np.linalg.norm(values[:, 3:], axis=1)
        if not np.isfinite(values).all() or np.any(norms == 0.0):
            raise ValueError("camera poses must be finite with nonzero quaternions")
        values[:, 3:] /= norms[:, None]
        self._local_pose[camera][selected] = values
        if self.spec(camera).mount_body_ids is None:
            self._world_pose[camera] = self._fixed_world_pose(self._local_pose[camera])

    def _fixed_world_pose(self, local_pose: np.ndarray) -> np.ndarray:
        result = local_pose.copy()
        result[:, :3] += self.env_origins
        return result

    def sync_mounts(self, state) -> None:
        body_q = None
        for camera, spec in self._specs.items():
            local = self._local_pose[camera]
            if spec.mount_body_ids is None:
                self._world_pose[camera] = self._fixed_world_pose(local)
                continue
            if body_q is None:
                if state is None or state.body_q is None:
                    raise RuntimeError("link-mounted cameras require a rigid state")
                body_q = np.asarray(state.body_q.numpy(), dtype=np.float32)
            body_ids = np.asarray(spec.mount_body_ids, dtype=np.int32)
            if np.any(body_ids < 0) or np.any(body_ids >= body_q.shape[0]):
                raise IndexError(f"camera {spec.name} mount body id is out of range")
            mount = body_q[body_ids]
            world = np.empty_like(local)
            world[:, :3] = mount[:, :3] + quaternion_rotate_xyzw(
                mount[:, 3:], local[:, :3]
            )
            world[:, 3:] = quaternion_multiply_xyzw(mount[:, 3:], local[:, 3:])
            world[:, 3:] /= np.linalg.norm(world[:, 3:], axis=1, keepdims=True)
            self._world_pose[camera] = world

    def world_poses(
        self, cameras: Sequence[CameraId] | None = None, env_ids=None
    ) -> np.ndarray:
        selected_cameras = self.resolve(cameras)
        selected_envs = self.env_selection(env_ids)
        return np.stack(
            [self._world_pose[camera][selected_envs] for camera in selected_cameras],
            axis=1,
        )

    def camera_to_world(
        self, cameras: Sequence[CameraId] | None = None, env_ids=None
    ) -> np.ndarray:
        poses = self.world_poses(cameras, env_ids)
        result = np.broadcast_to(
            np.eye(4, dtype=np.float32), (*poses.shape[:2], 4, 4)
        ).copy()
        result[..., :3, :3] = quaternion_to_matrix_xyzw(poses[..., 3:])
        result[..., :3, 3] = poses[..., :3]
        return result

    def intrinsics(self, camera: CameraId) -> np.ndarray:
        spec = self.spec(camera)
        if spec.intrinsics is not None:
            return np.asarray(spec.intrinsics, dtype=np.float32).reshape(3, 3)
        fy = 0.5 * spec.height / np.tan(np.deg2rad(spec.vertical_fov_degrees) * 0.5)
        fx = fy
        return np.asarray(
            [
                [fx, 0.0, spec.width * 0.5],
                [0.0, fy, spec.height * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def batch_intrinsics(self, cameras, env_ids=None) -> np.ndarray:
        selected_cameras = self.resolve(cameras)
        selected_envs = self.env_selection(env_ids)
        per_camera = np.stack([self.intrinsics(camera) for camera in selected_cameras])
        return np.broadcast_to(
            per_camera[None, ...], (selected_envs.size, *per_camera.shape)
        ).copy()


class CameraViewerMixin:
    """Viewer methods implementing the shared named-camera contract."""

    def _configure_camera_api(
        self, num_envs: int = 1, env_origins: np.ndarray | None = None
    ) -> None:
        if env_origins is None:
            env_origins = np.zeros((num_envs, 3), dtype=np.float32)
        if hasattr(self, "_camera_registry"):
            self._camera_registry.configure_environments(num_envs, env_origins)
        else:
            self._camera_registry = CameraRegistry(num_envs, env_origins)
        self._physics_frame = 0
        self._physics_timestamp = 0.0
        self._camera_state = None
        self._shape_semantic_ids = np.empty(0, dtype=np.int32)
        self._semantic_labels = ("background",)

    def configure_environments(self, num_envs: int, env_origins: np.ndarray) -> None:
        self._configure_camera_api(num_envs, env_origins)

    def add_camera(self, spec: CameraSpec) -> CameraId:
        camera = self._camera_registry.add(spec)
        if self._camera_state is not None:
            self._camera_registry.sync_mounts(self._camera_state)
        return camera

    def remove_camera(self, camera: CameraId) -> None:
        self._camera_registry.remove(camera)

    def set_camera_pose(self, camera: CameraId, pose, *, env_ids=None) -> None:
        self._camera_registry.set_local_pose(camera, pose, env_ids)

    def sync_camera_mounts(self, state) -> None:
        self._camera_state = state
        self._camera_registry.sync_mounts(state)

    def set_physics_metadata(self, frame: int, timestamp: float) -> None:
        self._physics_frame = int(frame)
        self._physics_timestamp = float(timestamp)

    def set_shape_semantics(self, shape_semantic_ids, semantic_labels) -> None:
        ids = np.asarray(shape_semantic_ids, dtype=np.int32)
        labels = tuple(str(label) for label in semantic_labels)
        if ids.ndim != 1 or np.any(ids < 0):
            raise ValueError(
                "shape_semantic_ids must be a non-negative one-dimensional array"
            )
        if not labels or labels[0] != "background":
            raise ValueError("semantic_labels[0] must be 'background'")
        if ids.size and int(ids.max()) >= len(labels):
            raise ValueError("shape semantic id has no corresponding semantic label")
        self._shape_semantic_ids = ids.copy()
        self._semantic_labels = labels

    def get_camera_intrinsics(self, camera: CameraId) -> np.ndarray:
        return self._camera_registry.intrinsics(camera)

    def get_camera_extrinsics(self, camera: CameraId, env_ids=None) -> np.ndarray:
        return self._camera_registry.camera_to_world([camera], env_ids)[:, 0]
