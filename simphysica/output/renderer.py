"""SimOptica-backed Newton viewer.

This module adapts Newton's ``ViewerBase`` primitive stream to the Python
bindings exposed by ``SimOptica`` (``simoptica.Renderer``). It is intended as a
headless or OpenCV-displayed Vulkan PBR path-tracing sink for solver demos:
simulations still call ``begin_frame``/``log_state``/``log_points``/``end_frame``
through the standard Newton viewer API, while this class turns meshes and
instances into SimOptica scene mutations.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.utils import color_srgb_to_linear, solidify_mesh

from .camera import (
    CameraBatch,
    CameraCapabilityError,
    CameraViewerMixin,
    quaternion_rotate_xyzw,
)
from .display import OpenCVDisplay


@dataclass(frozen=True)
class CudaArrayView:
    """Non-owning descriptor for a CUDA-resident Warp array."""

    ptr: int
    device: str
    cuda_id: int
    dtype: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    lanes: int
    itemsize: int
    logical_shape: tuple[int, ...]
    logical_strides: tuple[int, ...]
    contiguous: bool
    source: str = ""

    @property
    def nbytes(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count * self.itemsize

    def as_dict(self) -> dict[str, Any]:
        return {
            "ptr": self.ptr,
            "device": self.device,
            "cuda_id": self.cuda_id,
            "dtype": self.dtype,
            "shape": self.shape,
            "strides": self.strides,
            "lanes": self.lanes,
            "itemsize": self.itemsize,
            "logical_shape": self.logical_shape,
            "logical_strides": self.logical_strides,
            "contiguous": self.contiguous,
            "nbytes": self.nbytes,
            "source": self.source,
        }


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _is_cuda_wp_array(value: Any) -> bool:
    if not isinstance(value, wp.array):
        return False
    return bool(getattr(getattr(value, "device", None), "is_cuda", False))


def cuda_array_view(value: Any, *, source: str = "") -> CudaArrayView | None:
    """Return a CUDA pointer descriptor without copying a Warp array to host."""

    if not _is_cuda_wp_array(value):
        return None

    shape = tuple(int(dim) for dim in value.shape)
    strides = tuple(int(stride) for stride in value.strides)
    size = int(value.size)
    capacity = int(value.capacity)
    itemsize = capacity // size if size > 0 else 0
    lanes = int(getattr(value.dtype, "_length_", 1) or 1)
    scalar_stride = (
        itemsize // lanes if lanes > 0 and itemsize % lanes == 0 else itemsize
    )
    logical_shape = shape + ((lanes,) if lanes > 1 else ())
    logical_strides = strides + ((scalar_stride,) if lanes > 1 else ())
    contiguous_attr = getattr(value, "is_contiguous", True)
    contiguous = bool(
        contiguous_attr() if callable(contiguous_attr) else contiguous_attr
    )
    dtype = getattr(value.dtype, "__name__", str(value.dtype))

    return CudaArrayView(
        ptr=int(value.ptr),
        device=str(value.device),
        cuda_id=int(value.device.ordinal),
        dtype=dtype,
        shape=shape,
        strides=strides,
        lanes=lanes,
        itemsize=itemsize,
        logical_shape=logical_shape,
        logical_strides=logical_strides,
        contiguous=contiguous,
        source=source,
    )


def _require_cuda_array_view(value: Any, *, source: str) -> CudaArrayView:
    view = cuda_array_view(value, source=source)
    if view is None:
        typename = type(value).__name__
        device = getattr(value, "device", None)
        raise RuntimeError(
            f"GPU resident renderer path requires {source} to be a CUDA wp.array; got {typename} on {device}"
        )
    return view


def _optional_cuda_array_view(
    value: Any,
    *,
    source: str,
    allow_scalar: bool = False,
    allow_static_sequence: bool = False,
) -> CudaArrayView | None:
    if value is None:
        return None
    if allow_scalar and isinstance(value, int | float | np.number):
        return None
    if (
        allow_static_sequence
        and isinstance(value, tuple | list)
        and len(value) <= 4
        and not any(isinstance(v, tuple | list | np.ndarray) for v in value)
    ):
        return None
    view = cuda_array_view(value, source=source)
    if view is None:
        typename = type(value).__name__
        device = getattr(value, "device", None)
        raise RuntimeError(
            f"GPU resident renderer path requires {source} to stay on CUDA; got {typename} on {device}"
        )
    return view


class RendererImportError(RuntimeError):
    """Raised when the local SimOptica Python module cannot be loaded."""


def _default_renderer_root() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents[2:]:
        candidate = parent / "simoptica"
        if candidate.is_dir():
            return candidate
    return module_path.parents[2] / "simoptica"


def _resolve_renderer_root(renderer_root: str | Path | None = None) -> Path:
    return Path(
        renderer_root or os.environ.get("SIMOPTICA_ROOT") or _default_renderer_root()
    )


def _default_scene_path(renderer_root: Path) -> Path | None:
    override = os.environ.get("SIMPHYSICA_RENDERER_SCENE_PATH")
    if override is not None:
        if override.strip().lower() in {"", "0", "off", "none"}:
            return None
        return Path(override)
    return None


def _default_project_path(renderer_root: Path) -> Path | None:
    override = os.environ.get("SIMPHYSICA_RENDERER_PROJECT_PATH")
    if override is not None:
        if override.strip().lower() in {"", "0", "off", "none"}:
            return None
        return Path(override)
    return None


def _load_json_project(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize3(value: Any) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(vec)
    if norm <= 0.0:
        raise ValueError(f"zero-length vector cannot be normalized: {value}")
    return vec / norm


def _camera_to_world_matrix(camera: dict[str, Any]) -> np.ndarray:
    eye = np.asarray(camera["eye"], dtype=np.float64).reshape(3)
    center = np.asarray(
        camera.get("ctr", camera.get("center")), dtype=np.float64
    ).reshape(3)
    up = np.asarray(camera["up"], dtype=np.float64).reshape(3)
    forward = _normalize3(center - eye)
    right = _normalize3(np.cross(forward, up))
    true_up = np.cross(right, forward)

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = right
    matrix[:3, 1] = true_up
    matrix[:3, 2] = -forward
    matrix[:3, 3] = eye
    return matrix


def _load_simoptica_renderer(renderer_root: str | Path | None = None):
    root = _resolve_renderer_root(renderer_root)
    bin_dir = root / "_bin" / "Release"
    if not bin_dir.exists():
        raise RendererImportError(f"SimOptica binaries not found: {bin_dir}")

    os.environ.setdefault("SIMOPTICA_SHADER_DIR", str(root / "shaders"))
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(bin_dir))
    if str(bin_dir) not in sys.path:
        sys.path.insert(0, str(bin_dir))

    try:
        import simoptica  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RendererImportError(f"failed to import simoptica from {bin_dir}") from exc
    return simoptica


class _SimOpticaViewerBackend:
    """Thin adapter exposing RendererViewer operations over ``simoptica.Renderer``."""

    def __init__(
        self, simoptica_mod, width: int, height: int, *, dlss: bool = True
    ) -> None:
        self._simoptica = simoptica_mod
        self.width = int(width)
        self.height = int(height)
        cfg = simoptica_mod.RendererConfig()
        cfg.width = self.width
        cfg.height = self.height
        shader_dir = os.environ.get("SIMOPTICA_SHADER_DIR")
        if shader_dir and Path(shader_dir).is_dir() and hasattr(cfg, "shader_dir"):
            cfg.shader_dir = shader_dir
        dlss_avail = bool(getattr(simoptica_mod, "BUILD_ENABLE_DLSS", False))
        cfg.denoiser = (
            simoptica_mod.DenoiserMode.DLSS_RR
            if (dlss and dlss_avail)
            else simoptica_mod.DenoiserMode.OFF
        )
        cfg.require_dlss = False
        cfg.enable_cuda_interop = False
        self._renderer = simoptica_mod.Renderer(cfg)
        self._dlss_enabled = bool(dlss and dlss_avail)
        self._lights: list[Any] = []
        self._camera = simoptica_mod.CameraSpec()
        self._camera.camera_id = "viewer"
        self._camera.width = self.width
        self._camera.height = self.height
        self._last_rgb: np.ndarray | None = None
        self._texture_cache: dict[str, int] = {}

        tm = simoptica_mod.TonemapSpec()
        tm.method = simoptica_mod.TonemapMethod.KHRONOS_PBR_NEUTRAL
        tm.exposure = 1.0
        tm.active = True
        self._renderer.set_tonemap(tm)

    def load_scene(self, path: str) -> bool:
        p = Path(path)
        if p.suffix.lower() not in {".glb", ".gltf"}:
            raise RuntimeError(
                f"SimOptica viewer supports .glb/.gltf scenes, got: {path}"
            )
        mesh_ids = self._renderer.load_glb(str(p))
        eye = np.eye(4, dtype=np.float32)
        for mid in mesh_ids:
            self._renderer.add_instance(int(mid), eye, True)
        return True

    def set_dlss(self, enabled: bool, _size_mode: int = 1) -> None:
        dlss_avail = bool(getattr(self._simoptica, "BUILD_ENABLE_DLSS", False))
        self._dlss_enabled = bool(enabled and dlss_avail)

    def set_sky(self, enabled: bool) -> None:
        env = self._simoptica.EnvironmentSpec()
        env.enabled = bool(enabled)
        if enabled:
            env.ambient_color = [0.65, 0.72, 0.82]
            env.ambient_intensity = 0.25
            env.sky_zenith = [0.35, 0.45, 0.65]
            env.sky_horizon = [0.75, 0.78, 0.82]
            env.sky_ground = [0.18, 0.18, 0.20]
        self._renderer.set_environment(env)

    def add_point_light(
        self,
        *,
        position: list[float],
        color: list[float],
        intensity: float,
    ) -> None:
        lt = self._simoptica.LightSpec()
        lt.type = self._simoptica.LightType.POINT
        lt.position = [float(v) for v in position[:3]]
        lt.color = [float(v) for v in color[:3]]
        lt.intensity = float(intensity)
        lt.radius = 0.15
        lt.attenuation_mode = 2
        lt.enabled = True
        self._lights.append(lt)
        self._renderer.set_lights(self._lights)

    def set_camera_lookat(
        self,
        *,
        eye: list[float],
        center: list[float],
        up: list[float],
        fov_y_degrees: float,
    ) -> None:
        c2w = _camera_to_world_matrix({"eye": eye, "center": center, "up": up})
        fy = (
            0.5
            * self.height
            / max(math.tan(math.radians(float(fov_y_degrees)) * 0.5), 1e-5)
        )
        cam = self._simoptica.CameraSpec()
        cam.camera_id = "viewer"
        cam.width = self.width
        cam.height = self.height
        cam.fx = float(fy)
        cam.fy = float(fy)
        cam.cx = float(self.width) * 0.5
        cam.cy = float(self.height) * 0.5
        cam.near_plane = 0.01
        cam.far_plane = 200.0
        cam.set_pose_row_major(np.ascontiguousarray(c2w, dtype=np.float32))
        self._camera = cam

    def _upload_texture(self, path: str) -> int:
        cached = self._texture_cache.get(path)
        if cached is not None:
            return cached
        from PIL import Image

        pixels = np.ascontiguousarray(
            np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
        )
        tex_id = int(self._renderer.create_texture(pixels, True))
        self._texture_cache[path] = tex_id
        return tex_id

    def add_mesh(
        self,
        positions: np.ndarray,
        indices: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        texcoords0: np.ndarray | None = None,
        material: dict[str, Any] | None = None,
        base_color: list[float] | None = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> int:
        pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        idx = np.ascontiguousarray(indices, dtype=np.uint32).reshape(-1)
        nrm = None
        if normals is not None and np.asarray(normals).size > 0:
            nrm = np.ascontiguousarray(normals, dtype=np.float32).reshape(-1, 3)
        uvs = None
        if texcoords0 is not None and np.asarray(texcoords0).size > 0:
            uvs = np.ascontiguousarray(texcoords0, dtype=np.float32).reshape(-1, 2)

        mat = self._simoptica.MaterialSpec()
        if material is not None:
            bc = list(material.get("base_color", [1.0, 1.0, 1.0]))
            mat.base_color = [float(bc[0]), float(bc[1]), float(bc[2]), 1.0]
            mat.roughness = float(material.get("roughness", roughness))
            mat.metallic = float(material.get("metallic", metallic))
            tex_path = material.get("base_color_texture")
            if tex_path:
                mat.base_color_texture = self._upload_texture(str(tex_path))
        else:
            bc = list(base_color if base_color is not None else [0.7, 0.7, 0.7])
            mat.base_color = [float(bc[0]), float(bc[1]), float(bc[2]), 1.0]
            mat.roughness = float(roughness)
            mat.metallic = float(metallic)
        mat_id = int(self._renderer.create_material(mat))
        try:
            return int(
                self._renderer.add_mesh(
                    pos, idx, normals=nrm, uvs=uvs, material_id=mat_id
                )
            )
        except Exception:
            if hasattr(self._renderer, "destroy_material"):
                self._renderer.destroy_material(mat_id)
            raise

    def add_instance(self, mesh_handle: int, matrix: np.ndarray) -> int:
        return int(
            self._renderer.add_instance(
                int(mesh_handle),
                np.ascontiguousarray(matrix, dtype=np.float32).reshape(4, 4),
                True,
            )
        )

    def set_instance_visible(self, instance_handle: int, visible: bool) -> None:
        self._renderer.set_instance_visible(int(instance_handle), bool(visible))

    def set_instance_transform(self, instance_handle: int, matrix: np.ndarray) -> None:
        handles = np.array([int(instance_handle)], dtype=np.uint64)
        mats = np.ascontiguousarray(matrix, dtype=np.float32).reshape(1, 4, 4)
        self._renderer.set_instance_transforms(handles, mats)

    def render(self, accum_frames: int = 1) -> None:
        budget = self._simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = max(1, int(accum_frames) * 4)
        budget.max_surface_index = 4
        budget.denoiser = (
            self._simoptica.DenoiserMode.DLSS_RR
            if self._dlss_enabled
            else self._simoptica.DenoiserMode.OFF
        )
        out = self._renderer.render_views([self._camera], budget)
        self._last_rgb = out["rgb"][0]

    def readback_rgba(self) -> np.ndarray:
        if self._last_rgb is None:
            return np.zeros((self.height, self.width, 4), dtype=np.uint8)
        if hasattr(self._simoptica, "rgb_to_rgba"):
            return self._simoptica.rgb_to_rgba(self._last_rgb, 255)
        rgba = np.empty((self.height, self.width, 4), dtype=np.uint8)
        rgba[..., :3] = self._last_rgb
        rgba[..., 3] = 255
        return rgba

    def shutdown(self) -> None:
        if not self._renderer.is_closed:
            self._renderer.close()


def _array_to_numpy(value: Any, *, dtype=None) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, wp.array):
        arr = value.numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def _first_color(colors: Any, default: tuple[float, float, float]) -> list[float]:
    arr = _array_to_numpy(colors, dtype=np.float32)
    if arr is None or arr.size < 3:
        return [float(default[0]), float(default[1]), float(default[2])]
    flat = arr.reshape(-1, arr.shape[-1] if arr.ndim > 1 else arr.size)
    return [float(flat[0, 0]), float(flat[0, 1]), float(flat[0, 2])]


def _first_material(
    materials: Any, default: tuple[float, float]
) -> tuple[float, float]:
    rows = _array_rows(materials, 4)
    if rows is None:
        return default
    roughness = float(np.clip(rows[0, 0], 0.0, 1.0))
    metallic = float(np.clip(rows[0, 1], 0.0, 1.0))
    return roughness, metallic


def _array_rows(value: Any, width: int) -> np.ndarray | None:
    arr = _array_to_numpy(value, dtype=np.float32)
    if arr is None or arr.size < width:
        return None
    if arr.ndim == 1:
        arr = arr.reshape(1, width) if arr.size == width else arr.reshape(-1, width)
    else:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] < width:
        return None
    return arr[:, :width]


def _is_simulation_plane_mesh(name: str) -> bool:
    return name.startswith("/geometry/plane_")


def _quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _transform_to_matrix(
    transform: np.ndarray, scale: np.ndarray | None = None
) -> np.ndarray:
    tf = np.asarray(transform, dtype=np.float32).reshape(-1)
    mat = np.eye(4, dtype=np.float32)
    if tf.size == 7:
        mat[:3, :3] = _quat_xyzw_to_matrix(tf[3:7])
        mat[:3, 3] = tf[:3]
    elif tf.size == 16:
        mat[:, :] = tf.reshape(4, 4)
    else:
        raise ValueError(f"expected transform with 7 or 16 floats, got {tf.size}")

    if scale is not None:
        scl = np.asarray(scale, dtype=np.float32).reshape(3)
        mat[:3, :3] = mat[:3, :3] @ np.diag(scl)
    return np.ascontiguousarray(mat, dtype=np.float32)


def _sphere_mesh(radius: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = newton.Mesh.create_sphere(radius, compute_inertia=False)
    positions = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    indices = np.asarray(mesh.indices, dtype=np.uint32).reshape(-1)
    normals = np.asarray(mesh.normals, dtype=np.float32).reshape(-1, 3)
    return positions, indices, normals


class RendererViewer(CameraViewerMixin, newton.viewer.ViewerBase):
    """Newton ViewerBase sink backed by ``SimOptica`` (``simoptica.Renderer``)."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        renderer_root: str | Path | None = None,
        scene_path: str | Path | None = None,
        project_path: str | Path | None = None,
        pipeline: int = 1,
        accum_frames: int = 1,
        num_frames: int | None = None,
        camera_eye: tuple[float, float, float] = (2.5, -2.5, 2.0),
        camera_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
        fov_y_degrees: float = 45.0,
        lighting: bool = True,
        sky: bool = True,
        shadows: int = 2,
        dlss: bool = True,
        dlss_size_mode: int = 1,
        point_light_position: tuple[float, float, float] = (2.0, -3.0, 4.0),
        point_light_color: tuple[float, float, float] = (1.0, 0.92, 0.82),
        point_light_intensity: float = 120.0,
        show_window: bool = False,
        window_title: str = "solver renderer",
        window_backend: str = "opencv",
        target_fps: float = 0.0,
        gpu_resident: bool | None = None,
    ):
        del pipeline, shadows
        super().__init__()
        renderer_root_path = _resolve_renderer_root(renderer_root)
        project_path_resolved = (
            Path(project_path)
            if project_path is not None
            else _default_project_path(renderer_root_path)
        )
        project_data = _load_json_project(project_path_resolved)
        renderer_cfg = (
            project_data.get("renderer", {}) if project_data is not None else {}
        )
        environment_cfg = (
            project_data.get("environment", {}) if project_data is not None else {}
        )
        source_camera = project_data.get("camera") if project_data is not None else None
        if project_data is not None:
            lighting = bool(renderer_cfg.get("lightingEnabled", lighting))
            sky = bool(environment_cfg.get("enabled", sky))
            dlss = bool(renderer_cfg.get("dlssEnabled", dlss))
            dlss_size_mode = int(renderer_cfg.get("dlssSizeMode", dlss_size_mode))
            if source_camera is not None:
                fov_y_degrees = float(source_camera.get("fov", fov_y_degrees))

        if gpu_resident is None:
            gpu_resident = _env_flag("SIMPHYSICA_RENDERER_GPU_RESIDENT")
        if bool(gpu_resident):
            raise NotImplementedError(
                "gpu_resident=True is not yet supported by the SimOptica viewer backend; "
                "pass gpu_resident=False."
            )

        if not show_window:
            self.window_backend = "none"
        else:
            requested_window_backend = window_backend.lower().strip()
            if requested_window_backend not in {"opencv", "none"}:
                raise ValueError(
                    f"window_backend must be 'opencv' or 'none' for headless SimOptica, got {window_backend!r}"
                )
            self.window_backend = requested_window_backend

        simoptica_mod = _load_simoptica_renderer(renderer_root_path)
        self.renderer = _SimOpticaViewerBackend(
            simoptica_mod, width, height, dlss=bool(dlss)
        )

        self.width = width
        self.height = height
        self.accum_frames = accum_frames
        self.num_frames = num_frames
        self.frame = 0
        self._closed = False
        self._quit = False
        self._paused = False
        self.gpu_resident = False
        self._target_frame_time = 1.0 / target_fps if target_fps > 0.0 else 0.0
        self._last_present_time = 0.0
        self._last_frame_done_time = 0.0
        self._fps_instant = 0.0
        self._fps_ema = 0.0
        self._frame_dt_samples: list[float] = []
        self._render_dt_samples: list[float] = []
        self._readback_dt_samples: list[float] = []
        self._last_render_dt = 0.0
        self._last_readback_dt = 0.0
        self._readback_count = 0
        self._has_rendered_frame = False
        self._active_camera: tuple[int, int] | None = None
        self._configure_camera_api()
        self._display = (
            OpenCVDisplay(window_title) if self.window_backend == "opencv" else None
        )
        self._mesh_handles: dict[str, int] = {}
        self._mesh_sources: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray, list[float], float, float]
        ] = {}
        self._instance_batches: dict[str, list[int]] = {}
        self._mesh_textures: dict[str, tuple[np.ndarray, str]] = {}
        self._texture_directory: tempfile.TemporaryDirectory | None = None
        self._instance_appearances: dict[str, list[str]] = {}
        self._instance_colors: dict[str, list[list[float]]] = {}
        self._instance_materials: dict[str, list[tuple[float, float]]] = {}
        self._scalars: dict[str, list[float]] = {}
        self._gpu_inputs: dict[str, dict[str, Any]] = {}
        self._gpu_input_sources: dict[str, dict[str, Any]] = {}
        self._gpu_static_input_keys: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._pending_gpu_updates: dict[str, dict[str, Any]] = {}
        self.scene_path = (
            Path(scene_path)
            if scene_path is not None
            else _default_scene_path(renderer_root_path)
        )
        self.project_path = project_path_resolved
        self.project_data = project_data
        self.runtime_project_path: Path | None = None

        if self.scene_path is not None and not self.renderer.load_scene(
            str(self.scene_path)
        ):
            raise RuntimeError(f"renderer load_scene failed: {self.scene_path}")

        self.renderer.set_dlss(bool(dlss), int(dlss_size_mode))
        self.renderer.set_sky(bool(sky))
        if lighting and point_light_intensity > 0.0:
            self.renderer.add_point_light(
                position=list(point_light_position),
                color=list(point_light_color),
                intensity=float(point_light_intensity),
            )
        self.renderer.set_camera_lookat(
            eye=list(camera_eye),
            center=list(camera_center),
            up=list(camera_up),
            fov_y_degrees=float(fov_y_degrees),
        )

    def _apply_active_camera(self) -> None:
        if self._active_camera is None:
            return
        camera, env_id = self._active_camera
        spec = self._camera_registry.spec(camera)
        pose = self._camera_registry.world_poses([camera], [env_id])[0, 0]
        forward = quaternion_rotate_xyzw(
            pose[3:], np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        )
        up = quaternion_rotate_xyzw(
            pose[3:], np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        )
        if spec.intrinsics is None:
            fov_y_degrees = spec.vertical_fov_degrees
        else:
            intrinsics = np.asarray(spec.intrinsics, dtype=np.float64).reshape(3, 3)
            fov_y_degrees = float(
                np.degrees(2.0 * np.arctan(0.5 * spec.height / intrinsics[1, 1]))
            )
        self.renderer.set_camera_lookat(
            eye=pose[:3].tolist(),
            center=(pose[:3] + forward).tolist(),
            up=up.tolist(),
            fov_y_degrees=fov_y_degrees,
        )

    def activate_camera(self, camera: int, *, env_id: int = 0) -> None:
        """Select one registered camera for subsequent renders and readback."""

        selected_camera = self._camera_registry.resolve([camera])[0]
        selected_env = int(self._camera_registry.env_selection([env_id])[0])
        spec = self._camera_registry.spec(selected_camera)
        if (spec.width, spec.height) != (self.width, self.height):
            raise CameraCapabilityError(
                "SimOptica framebuffer resolution "
                f"{(self.width, self.height)} does not match camera "
                f"{spec.name!r} resolution {(spec.width, spec.height)}"
            )
        if self._active_camera != (selected_camera, selected_env):
            self._has_rendered_frame = False
        self._active_camera = (selected_camera, selected_env)
        self._apply_active_camera()

    def sync_camera_mounts(self, state) -> None:
        super().sync_camera_mounts(state)
        if self._active_camera is not None:
            self._has_rendered_frame = False
        self._apply_active_camera()

    def capture(
        self,
        cameras=None,
        *,
        env_ids=None,
        outputs=("rgb",),
    ) -> CameraBatch:
        """Read back the latest rendered frame through the shared camera API."""

        selected_cameras = self._camera_registry.resolve(cameras)
        selected_envs = self._camera_registry.env_selection(env_ids)
        if len(selected_cameras) != 1 or selected_envs.size != 1:
            raise CameraCapabilityError(
                "SimOptica viewer capture supports exactly one camera in one environment"
            )
        if tuple(outputs) != ("rgb",):
            raise CameraCapabilityError("SimOptica viewer capture only supports RGB")
        selected = (selected_cameras[0], int(selected_envs[0]))
        if self._active_camera != selected:
            raise CameraCapabilityError(
                "activate_camera() must select the requested camera before rendering"
            )
        if not self._has_rendered_frame:
            raise RuntimeError("render one frame before SimOptica viewer capture")

        rgba = np.asarray(self.renderer.readback_rgba())
        spec = self._camera_registry.spec(selected[0])
        if rgba.ndim != 3 or rgba.shape[:2] != (spec.height, spec.width):
            raise CameraCapabilityError(
                f"SimOptica framebuffer {rgba.shape} does not match camera "
                f"resolution {(spec.height, spec.width)}"
            )
        if rgba.shape[2] not in (3, 4):
            raise CameraCapabilityError(
                f"SimOptica framebuffer must have 3 or 4 channels, got {rgba.shape[2]}"
            )
        rgb = np.ascontiguousarray(rgba[..., :3])
        return CameraBatch(
            rgb=rgb[None, None],
            depth=None,
            instance_id=None,
            semantic_id=None,
            semantic_labels=self._semantic_labels,
            camera_names=(spec.name,),
            env_ids=selected_envs,
            intrinsics=self._camera_registry.batch_intrinsics(
                selected_cameras, selected_envs
            ),
            camera_to_world=self._camera_registry.camera_to_world(
                selected_cameras, selected_envs
            ),
            physics_frame=self._physics_frame,
            timestamp=self._physics_timestamp,
        )

    def gpu_inputs(self) -> dict[str, dict[str, Any]]:
        """Return the latest GPU-resident input descriptors captured by name."""
        return {name: dict(values) for name, values in self._gpu_inputs.items()}

    def _raise_missing_gpu_input_api(self, api_name: str, stream_name: str) -> None:
        raise RuntimeError(
            f"GPU resident input for {stream_name!r} was captured, but this SimOptica viewer build does not expose "
            f"{api_name}. Keep gpu_resident disabled for host-batched SimOptica rendering."
        )

    def _static_cuda_input_value(
        self,
        stream_name: str,
        field_name: str,
        view: CudaArrayView | None,
        value: Any,
    ) -> Any:
        """Allow one registration-time readback for immutable appearance data."""

        if view is None:
            return value
        cache_key = (stream_name, field_name)
        source_key = (
            view.ptr,
            view.dtype,
            view.logical_shape,
            view.logical_strides,
        )
        previous = self._gpu_static_input_keys.get(cache_key)
        if previous is None:
            self._gpu_static_input_keys[cache_key] = source_key
            return value
        if previous != source_key:
            raise RuntimeError(
                "GPU resident renderer only supports registration-time CUDA "
                f"{field_name} for {stream_name!r}; the source buffer changed"
            )
        return None

    @staticmethod
    def _cuda_vector_count_and_stride(
        view: CudaArrayView, lanes: int, source: str
    ) -> tuple[int, int]:
        if len(view.logical_shape) < 2 or view.logical_shape[-1] != lanes:
            raise RuntimeError(
                f"GPU resident renderer expected {source} to have logical shape (N,{lanes}); "
                f"got {view.logical_shape} from {view.dtype}"
            )
        scalar_stride = (
            view.itemsize // view.lanes
            if view.lanes > 1 and view.itemsize % view.lanes == 0
            else view.itemsize
        )
        if not view.logical_strides or view.logical_strides[-1] != scalar_stride:
            raise RuntimeError(
                f"GPU resident renderer requires tightly packed float lanes for {source}; "
                f"got logical strides {view.logical_strides}"
            )
        return int(view.logical_shape[0]), int(view.logical_strides[0])

    @staticmethod
    def _handles_contiguous(handles: list[int], count: int) -> bool:
        if count == 0:
            return True
        return len(handles) >= count and all(
            handles[i] == handles[0] + i for i in range(count)
        )

    def _rebuild_gpu_instance_batch(
        self,
        name: str,
        handles: list[int],
        mesh_handles: list[int],
        appearances: list[str] | None = None,
        appearance_keys: list[str] | None = None,
    ) -> None:
        for instance in handles:
            self.renderer.set_instance_visible(instance, False)
        handles.clear()
        for mesh_handle in mesh_handles:
            instance = self.renderer.add_instance(
                mesh_handle, np.eye(4, dtype=np.float32)
            )
            if instance < 0:
                raise RuntimeError(f"renderer add_instance failed for {name}")
            handles.append(instance)
        if appearances is not None:
            appearances[:] = list(appearance_keys or [])

    def _flush_gpu_updates(self) -> None:
        pending = tuple(self._pending_gpu_updates.values())
        self._pending_gpu_updates.clear()
        for update in pending:
            if update["kind"] == "instances":
                self.renderer.set_instance_transforms_cuda(
                    update["first_instance"],
                    update["count"],
                    update["xform_ptr"],
                    update["xform_stride"],
                    update["scale_ptr"],
                    update["scale_stride"],
                )
            else:
                self.renderer.set_points_cuda(
                    update["first_instance"],
                    update["count"],
                    update["point_ptr"],
                    update["point_stride"],
                    update["radius_ptr"],
                    update["radius_stride"],
                    update["uniform_radius"],
                )

    def is_running(self) -> bool:
        if self.window_backend == "vulkan" and self.renderer.window_should_close():
            return False
        return (
            not self._closed
            and not self._quit
            and (self.num_frames is None or self.frame < self.num_frames)
        )

    def is_paused(self) -> bool:
        return self._paused

    def end_frame(self):
        if self._closed:
            return
        if self.gpu_resident:
            self._flush_gpu_updates()
        t0 = time.perf_counter()
        if self.window_backend == "vulkan":
            alive = self.renderer.present(self.accum_frames)
            render_done = time.perf_counter()
            self._last_render_dt = render_done - t0
            self._last_readback_dt = 0.0
            if not alive or self.renderer.window_should_close():
                self._quit = True
        else:
            self.renderer.render(self.accum_frames)
            render_done = time.perf_counter()
            self._last_render_dt = render_done - t0
            if self._display is not None:
                rgba = self.renderer.readback_rgba()
                self._readback_count += 1
                self._last_readback_dt = time.perf_counter() - render_done
                event = self._display.present(
                    rgba, overlay_text=self._fps_overlay_text()
                )
                if event.quit:
                    self._quit = True
                if event.toggle_pause:
                    self._paused = not self._paused
            else:
                self._last_readback_dt = 0.0

        if self._target_frame_time > 0.0:
            elapsed = time.perf_counter() - t0
            if elapsed < self._target_frame_time:
                time.sleep(self._target_frame_time - elapsed)
        self._last_present_time = time.perf_counter()
        self._record_frame_timing(self._last_present_time)
        self._has_rendered_frame = True
        self.frame += 1

    def _record_frame_timing(self, now: float) -> None:
        if self._last_frame_done_time > 0.0:
            dt = now - self._last_frame_done_time
            if dt > 0.0:
                self._fps_instant = 1.0 / dt
                self._fps_ema = (
                    self._fps_instant
                    if self._fps_ema <= 0.0
                    else 0.9 * self._fps_ema + 0.1 * self._fps_instant
                )
                self._frame_dt_samples.append(dt)
                self._render_dt_samples.append(self._last_render_dt)
                self._readback_dt_samples.append(self._last_readback_dt)
        self._last_frame_done_time = now

    def _fps_overlay_text(self) -> str:
        fps = self._fps_ema if self._fps_ema > 0.0 else self._fps_instant
        fps_text = f"{fps:5.1f}" if fps > 0.0 else "  -- "
        return (
            f"FPS {fps_text}  frame {self.frame}  {self.window_backend}"
            f"\nrender/present {self._last_render_dt * 1000.0:5.1f} ms  readback {self._last_readback_dt * 1000.0:4.1f} ms"
        )

    def close(self):
        if not self._closed:
            if self._display is not None:
                self._display.close()
            self.renderer.shutdown()
            if self._texture_directory is not None:
                self._texture_directory.cleanup()
                self._texture_directory = None
            if self.runtime_project_path is not None:
                try:
                    self.runtime_project_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if self._frame_dt_samples:
                avg_dt = sum(self._frame_dt_samples) / len(self._frame_dt_samples)
                avg_render_dt = (
                    sum(self._render_dt_samples) / len(self._render_dt_samples)
                    if self._render_dt_samples
                    else 0.0
                )
                avg_readback_dt = (
                    sum(self._readback_dt_samples) / len(self._readback_dt_samples)
                    if self._readback_dt_samples
                    else 0.0
                )
                print(
                    "Renderer FPS: "
                    f"backend={self.window_backend}, avg={1.0 / avg_dt:.2f}, min={1.0 / max(self._frame_dt_samples):.2f}, "
                    f"max={1.0 / min(self._frame_dt_samples):.2f}, frames={len(self._frame_dt_samples)}, "
                    f"avg_frame_ms={avg_dt * 1000.0:.2f}, avg_render_present_ms={avg_render_dt * 1000.0:.2f}, "
                    f"avg_readback_ms={avg_readback_dt * 1000.0:.2f}, readback_count={self._readback_count}"
                )
            self._closed = True

    def apply_forces(self, state: newton.State):
        return None

    def log_scalar(
        self,
        name: str,
        value: float | bool | np.number,
        *,
        clear: bool = False,
        smoothing: int = 1,
    ):
        if clear or name not in self._scalars:
            self._scalars[name] = []
        self._scalars[name].append(float(value))

    def log_array(self, name: str, array: wp.array[Any] | np.ndarray):
        return None

    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3]
        | wp.array[wp.float32]
        | tuple[float, float, float]
        | list[float]
        | None,
        width: float = 0.01,
        hidden: bool = False,
    ):
        return None

    def log_geo(
        self,
        name,
        geo_type,
        geo_scale,
        geo_thickness,
        geo_is_solid,
        geo_src=None,
        hidden=False,
    ):
        if geo_type not in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            return super().log_geo(
                name, geo_type, geo_scale, geo_thickness, geo_is_solid, geo_src, hidden
            )
        if not isinstance(geo_src, newton.Mesh):
            return super().log_geo(
                name, geo_type, geo_scale, geo_thickness, geo_is_solid, geo_src, hidden
            )
        vertex_count = len(geo_src.vertices)
        uvs = geo_src.uvs
        normals = geo_src.normals
        texture = geo_src.texture
        # Convex remeshing can retain the original mesh's now-invalid attributes.
        # Do not assign those UVs to unrelated hull vertices or alter physics geometry.
        if texture is not None and (uvs is None or len(uvs) != vertex_count):
            warnings.warn(
                f"Mesh {name!r} has {vertex_count} vertices but "
                f"{0 if uvs is None else len(uvs)} UVs after remeshing; using its base color",
                stacklevel=2,
            )
            texture = None
        if uvs is not None and len(uvs) != vertex_count:
            uvs = None
        if normals is not None and len(normals) != vertex_count:
            normals = None
        indices, points = geo_src.indices, geo_src.vertices
        # solidify_mesh emits each original vertex as an adjacent (+normal, -normal) pair.
        # ViewerBase 1.4 forwards the unexpanded UV/normal arrays for these expanded vertices.
        if not geo_is_solid:
            indices, points = solidify_mesh(indices, points, geo_thickness)
            uvs = None if uvs is None else np.repeat(uvs, 2, axis=0)
            if normals is not None:
                normals = np.repeat(normals, 2, axis=0)
                normals[1::2] *= -1
        self.log_mesh(
            self._qualify(name),
            wp.array(points, dtype=wp.vec3, device=self.device),
            wp.array(indices, dtype=wp.int32, device=self.device),
            normals=None
            if normals is None
            else wp.array(normals, dtype=wp.vec3, device=self.device),
            uvs=None
            if uvs is None
            else wp.array(uvs, dtype=wp.vec2, device=self.device),
            texture=texture,
            hidden=hidden,
        )

    def _prepare_mesh_texture(self, name, uvs, texture, vertex_count):
        uv = _array_to_numpy(uvs, dtype=np.float32)
        if uv is None or uv.size != vertex_count * 2:
            raise ValueError(f"Textured mesh {name!r} requires one UV pair per vertex")
        uv = np.ascontiguousarray(uv.reshape(-1, 2))
        if not np.isfinite(uv).all():
            raise ValueError(f"Textured mesh {name!r} has non-finite UVs")
        if isinstance(texture, (str, Path)):
            path = Path(texture).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
        else:
            from PIL import Image

            pixels = np.asarray(texture)
            if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or 0 in pixels.shape:
                raise ValueError(f"Texture for {name!r} must have shape (H, W, 3 or 4)")
            if np.issubdtype(pixels.dtype, np.floating):
                if (
                    not np.isfinite(pixels).all()
                    or pixels.min() < 0
                    or pixels.max() > 1
                ):
                    raise ValueError(
                        f"Float texture for {name!r} must contain finite values in [0, 1]"
                    )
                pixels = np.rint(pixels * 255).astype(np.uint8)
            elif pixels.dtype != np.uint8:
                raise ValueError(
                    f"Texture for {name!r} must be uint8 or normalized float"
                )
            if self._texture_directory is None:
                self._texture_directory = tempfile.TemporaryDirectory(
                    prefix="simphysica-renderer-textures-"
                )
            path = (
                Path(self._texture_directory.name) / f"{len(self._mesh_textures)}.png"
            )
            Image.fromarray(pixels).save(path)
        self._mesh_textures[name] = (uv, str(path))

    def _add_mesh_with_appearance(
        self, name, positions, indices, normals, color, roughness, metallic
    ):
        # Newton 1.4 stores display/sRGB colors; SimOptica accepts linear RGB factors.
        color = list(color_srgb_to_linear(color))
        texture = self._mesh_textures.get(name)
        if texture is not None:
            uv, path = texture
            return self.renderer.add_mesh(
                positions,
                indices,
                normals=normals,
                texcoords0=uv,
                material={
                    "base_color": color,
                    "roughness": roughness,
                    "metallic": metallic,
                    "base_color_texture": path,
                },
            )
        return self.renderer.add_mesh(
            positions,
            indices,
            normals=normals,
            base_color=color,
            roughness=roughness,
            metallic=metallic,
        )

    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
    ):
        if _is_simulation_plane_mesh(name):
            return
        if name in self._mesh_handles:
            return
        positions = _array_to_numpy(points, dtype=np.float32).reshape(-1, 3)
        idx = _array_to_numpy(indices, dtype=np.uint32).reshape(-1)
        nrm = _array_to_numpy(normals, dtype=np.float32)
        if nrm is None:
            nrm = np.empty((0, 3), dtype=np.float32)
        else:
            nrm = nrm.reshape(-1, 3)
        material_roughness = 0.5 if roughness is None else float(roughness)
        material_metallic = 0.0 if metallic is None else float(metallic)
        if texture is not None:
            self._prepare_mesh_texture(name, uvs, texture, len(positions))
        default_color = (1.0, 1.0, 1.0) if texture is not None else (0.7, 0.7, 0.7)
        base_color = list(color if color is not None else default_color)
        handle = self._add_mesh_with_appearance(
            name,
            positions,
            idx,
            nrm,
            base_color,
            material_roughness,
            material_metallic,
        )
        if handle < 0:
            raise RuntimeError(f"renderer add_mesh failed for {name}")
        self._mesh_handles[name] = handle
        self._mesh_sources[name] = (
            positions,
            idx,
            nrm,
            base_color,
            material_roughness,
            material_metallic,
        )

    def _mesh_handle_for_appearance_values(
        self,
        mesh: str,
        color: list[float],
        roughness: float,
        metallic: float,
    ) -> tuple[int, str]:
        source = self._mesh_sources.get(mesh)
        if source is None:
            return self._mesh_handles[mesh], mesh
        positions, indices, normals, _base_color, _base_roughness, _base_metallic = (
            source
        )
        color = [float(np.clip(c, 0.0, 1.0)) for c in color]
        roughness = float(np.clip(roughness, 0.0, 1.0))
        metallic = float(np.clip(metallic, 0.0, 1.0))
        key = (
            f"{mesh}#color={color[0]:.4f},{color[1]:.4f},{color[2]:.4f}"
            f"#mat={roughness:.4f},{metallic:.4f}"
        )
        if key in self._mesh_handles:
            return self._mesh_handles[key], key
        handle = self._add_mesh_with_appearance(
            mesh,
            positions,
            indices,
            normals,
            color,
            roughness,
            metallic,
        )
        if handle < 0:
            raise RuntimeError(f"renderer add_mesh failed for {key}")
        self._mesh_handles[key] = handle
        if mesh in self._mesh_textures:
            self._mesh_textures[key] = self._mesh_textures[mesh]
        self._mesh_sources[key] = (
            positions,
            indices,
            normals,
            color,
            roughness,
            metallic,
        )
        return handle, key

    def _instance_appearance_values(
        self,
        name: str,
        mesh: str,
        count: int,
        colors: Any,
        materials: Any,
    ) -> tuple[list[list[float]], list[tuple[float, float]]]:
        source = self._mesh_sources.get(mesh)
        if source is None:
            base_color, base_roughness, base_metallic = [0.7, 0.7, 0.7], 0.5, 0.0
        else:
            (
                _positions,
                _indices,
                _normals,
                base_color,
                base_roughness,
                base_metallic,
            ) = source

        color_cache = self._instance_colors.setdefault(name, [])
        material_cache = self._instance_materials.setdefault(name, [])
        while len(color_cache) < count:
            color_cache.append(list(base_color))
        while len(material_cache) < count:
            material_cache.append((base_roughness, base_metallic))

        color_rows = _array_rows(colors, 3)
        if color_rows is not None:
            for i in range(count):
                row = color_rows[
                    0 if len(color_rows) == 1 else min(i, len(color_rows) - 1)
                ]
                color_cache[i] = [float(row[0]), float(row[1]), float(row[2])]

        material_rows = _array_rows(materials, 4)
        if material_rows is not None:
            for i in range(count):
                row = material_rows[
                    0 if len(material_rows) == 1 else min(i, len(material_rows) - 1)
                ]
                material_cache[i] = (float(row[0]), float(row[1]))

        return color_cache, material_cache

    def log_instances(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
    ):
        if _is_simulation_plane_mesh(mesh):
            return
        if mesh not in self._mesh_handles:
            return
        handles = self._instance_batches.setdefault(name, [])
        appearances = self._instance_appearances.setdefault(name, [])
        if hidden or xforms is None:
            self._pending_gpu_updates.pop(name, None)
            for instance in handles:
                self.renderer.set_instance_visible(instance, False)
            return

        if self.gpu_resident:
            xform_view = _require_cuda_array_view(xforms, source=f"{name}.xforms")
            count, xform_stride = self._cuda_vector_count_and_stride(
                xform_view, 7, f"{name}.xforms"
            )
            scale_view = _optional_cuda_array_view(scales, source=f"{name}.scales")
            color_view = _optional_cuda_array_view(
                colors, source=f"{name}.colors", allow_static_sequence=True
            )
            material_view = _optional_cuda_array_view(
                materials, source=f"{name}.materials", allow_static_sequence=True
            )
            static_colors = self._static_cuda_input_value(
                name, "colors", color_view, colors
            )
            static_materials = self._static_cuda_input_value(
                name, "materials", material_view, materials
            )
            scale_ptr = 0
            scale_stride = 3 * 4
            if scale_view is not None:
                scale_count, scale_stride = self._cuda_vector_count_and_stride(
                    scale_view, 3, f"{name}.scales"
                )
                if scale_count < count:
                    raise RuntimeError(
                        f"GPU resident renderer got {scale_count} scales for {count} instances in {name!r}"
                    )
                scale_ptr = scale_view.ptr
            self._gpu_inputs[name] = {
                "kind": "instances",
                "mesh": mesh,
                "count": count,
                "xforms": xform_view.as_dict(),
                "scales": scale_view.as_dict() if scale_view is not None else None,
                "colors": color_view.as_dict() if color_view is not None else None,
                "materials": material_view.as_dict()
                if material_view is not None
                else None,
            }
            self._gpu_input_sources[name] = {
                "xforms": xforms,
                "scales": scales,
                "colors": colors,
                "materials": materials,
            }
            color_cache, material_cache = self._instance_appearance_values(
                name, mesh, count, static_colors, static_materials
            )
            desired_mesh_handles: list[int] = []
            desired_keys: list[str] = []
            for i in range(count):
                roughness, metallic = material_cache[i]
                mesh_handle, key = self._mesh_handle_for_appearance_values(
                    mesh, color_cache[i], roughness, metallic
                )
                desired_mesh_handles.append(mesh_handle)
                desired_keys.append(key)
            if (
                len(handles) != count
                or not self._handles_contiguous(handles, count)
                or appearances[:count] != desired_keys
            ):
                self._rebuild_gpu_instance_batch(
                    name, handles, desired_mesh_handles, appearances, desired_keys
                )
            for i, instance in enumerate(handles):
                self.renderer.set_instance_visible(instance, i < count)
            if count > 0:
                self._pending_gpu_updates[name] = {
                    "kind": "instances",
                    "first_instance": handles[0],
                    "count": count,
                    "xform_ptr": xform_view.ptr,
                    "xform_stride": xform_stride,
                    "scale_ptr": scale_ptr,
                    "scale_stride": scale_stride,
                }
            return

        xf_np = _array_to_numpy(xforms, dtype=np.float32).reshape(-1, 7)
        sc_np = _array_to_numpy(scales, dtype=np.float32)
        if sc_np is not None:
            sc_np = sc_np.reshape(-1, 3)
        count = len(xf_np)
        color_cache, material_cache = self._instance_appearance_values(
            name, mesh, count, colors, materials
        )

        while len(handles) < count:
            i = len(handles)
            roughness, metallic = material_cache[i]
            mesh_handle, key = self._mesh_handle_for_appearance_values(
                mesh, color_cache[i], roughness, metallic
            )
            instance = self.renderer.add_instance(
                mesh_handle, np.eye(4, dtype=np.float32)
            )
            if instance < 0:
                raise RuntimeError(f"renderer add_instance failed for {name}")
            handles.append(instance)
            appearances.append(key)

        for i, instance in enumerate(handles):
            visible = i < count
            if visible:
                roughness, metallic = material_cache[i]
                mesh_handle, key = self._mesh_handle_for_appearance_values(
                    mesh, color_cache[i], roughness, metallic
                )
                if i >= len(appearances):
                    appearances.append("")
                if appearances[i] != key:
                    self.renderer.set_instance_visible(instance, False)
                    instance = self.renderer.add_instance(
                        mesh_handle, np.eye(4, dtype=np.float32)
                    )
                    if instance < 0:
                        raise RuntimeError(f"renderer add_instance failed for {name}")
                    handles[i] = instance
                    appearances[i] = key
            self.renderer.set_instance_visible(instance, visible)
            if visible:
                scale = sc_np[i] if sc_np is not None and i < len(sc_np) else None
                self.renderer.set_instance_transform(
                    instance, _transform_to_matrix(xf_np[i], scale)
                )

    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: wp.array[wp.vec3]
        | wp.array[wp.float32]
        | tuple[float, float, float]
        | list[float]
        | None = None,
        hidden: bool = False,
    ):
        mesh_name = f"{name}/point_sphere"
        if mesh_name not in self._mesh_handles:
            pos, idx, nrm = _sphere_mesh(1.0)
            if self.gpu_resident:
                if isinstance(colors, tuple | list) and len(colors) >= 3:
                    color = [float(c) for c in colors[:3]]
                elif cuda_array_view(colors, source=f"{name}.colors") is not None:
                    color = _first_color(colors, (0.3, 0.8, 0.9))
                else:
                    color = [0.3, 0.8, 0.9]
            else:
                color = _first_color(colors, (0.3, 0.8, 0.9))
            handle = self._add_mesh_with_appearance(
                mesh_name, pos, idx, nrm, color, 0.5, 0.0
            )
            if handle < 0:
                raise RuntimeError(f"renderer add_mesh failed for {mesh_name}")
            self._mesh_handles[mesh_name] = handle
            self._mesh_sources[mesh_name] = (pos, idx, nrm, color, 0.5, 0.0)

        handles = self._instance_batches.setdefault(name, [])
        if hidden or points is None:
            self._pending_gpu_updates.pop(name, None)
            for instance in handles:
                self.renderer.set_instance_visible(instance, False)
            return

        if self.gpu_resident:
            point_view = _require_cuda_array_view(points, source=f"{name}.points")
            count, point_stride = self._cuda_vector_count_and_stride(
                point_view, 3, f"{name}.points"
            )
            radius_view = _optional_cuda_array_view(
                radii, source=f"{name}.radii", allow_scalar=True
            )
            color_view = _optional_cuda_array_view(
                colors, source=f"{name}.colors", allow_static_sequence=True
            )
            self._static_cuda_input_value(name, "colors", color_view, colors)
            radius_ptr = 0
            radius_stride = 4
            uniform_radius = (
                float(radii) if isinstance(radii, int | float | np.number) else 0.01
            )
            if radius_view is not None:
                if len(radius_view.logical_shape) != 1:
                    raise RuntimeError(
                        f"GPU resident renderer expected {name}.radii to be a scalar array; got {radius_view.logical_shape}"
                    )
                radius_count = int(radius_view.logical_shape[0])
                if radius_count < count:
                    raise RuntimeError(
                        f"GPU resident renderer got {radius_count} radii for {count} points in {name!r}"
                    )
                radius_ptr = radius_view.ptr
                radius_stride = int(
                    radius_view.logical_strides[0]
                    if radius_view.logical_strides
                    else radius_view.itemsize
                )
            self._gpu_inputs[name] = {
                "kind": "points",
                "count": count,
                "points": point_view.as_dict(),
                "radii": radius_view.as_dict() if radius_view is not None else None,
                "colors": color_view.as_dict() if color_view is not None else None,
            }
            self._gpu_input_sources[name] = {
                "points": points,
                "radii": radii,
                "colors": colors,
            }
            mesh_handle = self._mesh_handles[mesh_name]
            if len(handles) != count or not self._handles_contiguous(handles, count):
                self._rebuild_gpu_instance_batch(name, handles, [mesh_handle] * count)
            for i, instance in enumerate(handles):
                self.renderer.set_instance_visible(instance, i < count)
            if count > 0:
                self._pending_gpu_updates[name] = {
                    "kind": "points",
                    "first_instance": handles[0],
                    "count": count,
                    "point_ptr": point_view.ptr,
                    "point_stride": point_stride,
                    "radius_ptr": radius_ptr,
                    "radius_stride": radius_stride,
                    "uniform_radius": uniform_radius,
                }
            return

        pts = _array_to_numpy(points, dtype=np.float32).reshape(-1, 3)
        if isinstance(radii, int | float):
            rad = np.full(len(pts), float(radii), dtype=np.float32)
        else:
            rad_np = _array_to_numpy(radii, dtype=np.float32)
            if rad_np is None:
                rad = np.full(len(pts), 0.01, dtype=np.float32)
            else:
                rad = np.broadcast_to(rad_np.reshape(-1), (len(pts),)).astype(
                    np.float32, copy=False
                )

        mesh_handle = self._mesh_handles[mesh_name]
        while len(handles) < len(pts):
            instance = self.renderer.add_instance(
                mesh_handle, np.eye(4, dtype=np.float32)
            )
            if instance < 0:
                raise RuntimeError(f"renderer add_instance failed for {name}")
            handles.append(instance)

        for i, instance in enumerate(handles):
            visible = i < len(pts)
            self.renderer.set_instance_visible(instance, visible)
            if visible:
                mat = np.eye(4, dtype=np.float32)
                mat[:3, 3] = pts[i]
                mat[:3, :3] *= float(rad[i])
                self.renderer.set_instance_transform(instance, mat)

    def readback_rgba(self) -> np.ndarray:
        return self.renderer.readback_rgba()


def build_renderer_viewer(**kwargs) -> newton.viewer.ViewerBase:
    """Construct a SimOptica-backed viewer."""
    return RendererViewer(**kwargs)
