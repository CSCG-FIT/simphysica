"""Headless multi-world camera viewer backed by Newton SensorTiledCamera."""

from __future__ import annotations

import math
import warnings

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.sensors import SensorTiledCamera

from .camera import CameraBatch, CameraCapabilityError, CameraId, CameraViewerMixin

_PARTICLE_SHAPE_ID = wp.constant(wp.uint32(0xFFFFFFFE))


@wp.kernel
def _pinhole_rays_from_intrinsics(
    inverse_intrinsics: wp.array(dtype=wp.mat33),
    clipping: wp.array(dtype=wp.vec2),
    rays: wp.array4d(dtype=wp.vec3),
):
    camera, y, x = wp.tid()
    direction = inverse_intrinsics[camera] * wp.vec3(
        float(x) + 0.5, float(y) + 0.5, 1.0
    )
    direction = wp.normalize(wp.vec3(direction[0], -direction[1], -direction[2]))
    rays[camera, y, x, 0] = direction * clipping[camera][0]
    rays[camera, y, x, 1] = direction


@wp.kernel
def _clip_camera_hits(
    clipping: wp.array(dtype=wp.vec2),
    depth: wp.array4d(dtype=wp.float32),
    color: wp.array4d(dtype=wp.uint32),
    shape: wp.array4d(dtype=wp.uint32),
    write_color: bool,
    write_shape: bool,
):
    world, camera, y, x = wp.tid()
    distance = depth[world, camera, y, x]
    if distance > 0.0:
        # SensorTiledCamera reports distance from the shifted ray origin.
        # Public depth stays referenced to the original camera optical centre.
        distance = distance + clipping[camera][0]
        if distance > clipping[camera][1]:
            distance = 0.0
            if write_color:
                color[world, camera, y, x] = wp.uint32(0)
            if write_shape:
                shape[world, camera, y, x] = wp.uint32(0xFFFFFFFF)
        depth[world, camera, y, x] = distance


@wp.func
def _pack_rgb(color: wp.vec3) -> wp.uint32:
    red = wp.clamp(wp.uint32(color[0] * 255.0), wp.uint32(0), wp.uint32(255))
    green = wp.clamp(wp.uint32(color[1] * 255.0), wp.uint32(0), wp.uint32(255))
    blue = wp.clamp(wp.uint32(color[2] * 255.0), wp.uint32(0), wp.uint32(255))
    return (
        (wp.uint32(255) << wp.uint32(24))
        | (blue << wp.uint32(16))
        | (green << wp.uint32(8))
        | red
    )


@wp.kernel
def _tint_particle_pixels(
    grid: wp.uint64,
    particle_position: wp.array(dtype=wp.vec3),
    particle_radius: wp.array(dtype=wp.float32),
    particle_world: wp.array(dtype=wp.int32),
    particle_color: wp.array(dtype=wp.vec3),
    camera_transforms: wp.array2d(dtype=wp.transform),
    camera_rays: wp.array4d(dtype=wp.vec3),
    depth_image: wp.array4d(dtype=wp.float32),
    shape_image: wp.array4d(dtype=wp.uint32),
    color_image: wp.array4d(dtype=wp.uint32),
    query_radius: float,
):
    world, camera, y, x = wp.tid()
    if shape_image[world, camera, y, x] != _PARTICLE_SHAPE_ID:
        return
    camera_transform = camera_transforms[camera, world]
    ray_origin = wp.transform_point(camera_transform, camera_rays[camera, y, x, 0])
    ray_direction = wp.transform_vector(camera_transform, camera_rays[camera, y, x, 1])
    hit = ray_origin + depth_image[world, camera, y, x] * ray_direction
    query = wp.hash_grid_query(grid, hit, query_radius)
    best_particle = wp.int32(-1)
    best_surface_error = query_radius
    for particle in query:
        if particle_world[particle] == world:
            surface_error = wp.abs(
                wp.length(hit - particle_position[particle]) - particle_radius[particle]
            )
            if surface_error < best_surface_error:
                best_surface_error = surface_error
                best_particle = particle
    if best_particle >= 0:
        color_image[world, camera, y, x] = _pack_rgb(particle_color[best_particle])


def _vertical_fov_radians(spec) -> float:
    if spec.intrinsics is None:
        return math.radians(spec.vertical_fov_degrees)
    focal_y = float(np.asarray(spec.intrinsics).reshape(3, 3)[1, 1])
    return 2.0 * math.atan(0.5 * spec.height / focal_y)


def _rgb_from_flat_rgba(
    rgba: np.ndarray,
    *,
    world_count: int,
    camera_count: int,
) -> np.ndarray:
    if (
        rgba.ndim != 4
        or rgba.shape[0] != world_count * camera_count
        or rgba.shape[-1] != 4
    ):
        raise ValueError("RGBA camera output has an unexpected shape")
    height, width = rgba.shape[1:3]
    return np.ascontiguousarray(
        rgba.reshape(world_count, camera_count, height, width, 4)[..., :3]
    )


def _semantic_from_shape_indices(
    shape_indices: np.ndarray,
    shape_semantic_ids: np.ndarray,
) -> np.ndarray:
    raw = np.asarray(shape_indices)
    lookup = np.asarray(shape_semantic_ids, dtype=np.int32)
    result = np.zeros(raw.shape, dtype=np.int32)
    valid = raw.astype(np.uint64, copy=False) < lookup.size
    result[valid] = lookup[raw[valid].astype(np.int64, copy=False)]
    return result


def _prepare_deformable_triangle_mesh(sensor: SensorTiledCamera, state) -> None:
    """Work around Newton/Warp releases that disagree on ``wp.Mesh`` kwargs.

    Newton's tiled-camera render context currently passes ``device=`` to
    ``wp.Mesh`` when a model contains triangle cloth.  Warp infers the device
    from the point/index arrays and no longer accepts that keyword.  Sync the
    double-buffered particle pointer first and create the mesh through Warp's
    current public constructor before Newton reaches its compatibility path.
    """

    sensor.sync_transforms(state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        context = getattr(sensor, "render_context", None)
    if context is None:
        # Newton 1.4 moved the render context behind the sensor's public
        # sync/update methods, which already prepare deformable geometry.
        return
    if context.has_triangle_mesh and context.triangle_mesh is None:
        context.triangle_mesh = wp.Mesh(
            points=context.triangle_points,
            indices=context.triangle_indices,
        )


class TiledCameraViewer(CameraViewerMixin, newton.viewer.ViewerBase):
    """A ViewerBase sink whose output is synchronized camera attachments."""

    def __init__(
        self,
        *,
        num_envs: int = 1,
        env_origins: np.ndarray | None = None,
        enable_shadows: bool = True,
    ) -> None:
        super().__init__()
        self._configure_camera_api(num_envs, env_origins)
        self._enable_shadows = enable_shadows
        self._sensor = None
        self._buffers_key = None
        self._camera_rays = None
        self._color_image = None
        self._depth_image = None
        self._shape_image = None
        self._particle_colors = None
        self._particle_color_grid = None
        self._particle_color_query_radius = 0.0
        self._closed = False

    def set_model(self, model: newton.Model | None, max_worlds: int | None = None):
        if max_worlds is not None:
            raise ValueError("TiledCameraViewer does not support max_worlds")
        self.model = model
        self._camera_state = None
        self._buffers_key = None
        if model is None:
            self._sensor = None
            self._particle_colors = None
            self._particle_color_grid = None
            return
        if model.world_count != self._camera_registry.num_envs:
            raise ValueError(
                "camera environment count must equal Newton model world_count"
            )
        self.device = model.device
        self._sensor = SensorTiledCamera(model=model)
        # Newton 1.2 exposed this as ``default_render_config``; the current
        # sensor API keeps the same option on ``render_config``.
        render_config = getattr(self._sensor, "default_render_config", None)
        if render_config is None:
            render_config = getattr(self._sensor, "render_config", None)
        if render_config is not None and hasattr(render_config, "enable_textures"):
            render_config.enable_textures = True
        self._sensor.utils.create_default_light(enable_shadows=self._enable_shadows)
        state = model.state()
        if model.shape_count:
            model.bvh_build_shapes(state)
        if state.particle_q is not None and state.particle_count:
            model.bvh_build_particles(state)
            table_dim = max(16, math.ceil(model.particle_count ** (1.0 / 3.0)) * 2)
            self._particle_color_grid = wp.HashGrid(
                table_dim,
                table_dim,
                table_dim,
                device=model.device,
            )
            self._particle_color_query_radius = (
                float(model.particle_radius.numpy().max()) * 1.25
            )

    def set_particle_colors(self, colors) -> None:
        """Register per-particle sRGB colors used by RGB camera captures."""

        if self.model is None:
            raise RuntimeError("set_model must be called before particle colors")
        values = np.asarray(colors, dtype=np.float32)
        if (
            values.shape != (self.model.particle_count, 3)
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "particle colors must have finite shape "
                f"({self.model.particle_count}, 3)"
            )
        if np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError("particle colors must be in [0, 1]")
        self._particle_colors = wp.array(
            values,
            dtype=wp.vec3,
            device=self.model.device,
        )

    def _prepare_buffers(self, cameras: tuple[CameraId, ...]):
        specs = [self._camera_registry.spec(camera) for camera in cameras]
        resolutions = {(spec.width, spec.height) for spec in specs}
        if len(resolutions) != 1:
            raise CameraCapabilityError(
                "one tiled capture requires all selected cameras to share a resolution"
            )
        width, height = resolutions.pop()
        intrinsics = np.stack(
            [self._camera_registry.intrinsics(camera) for camera in cameras]
        )
        clipping = np.asarray(
            [(spec.near, spec.far) for spec in specs], dtype=np.float32
        )
        key = (
            tuple(cameras),
            width,
            height,
            tuple(intrinsics.reshape(-1)),
            tuple(clipping.reshape(-1)),
        )
        if key == self._buffers_key:
            return
        assert self._sensor is not None
        try:
            inverse = np.linalg.inv(intrinsics)
        except np.linalg.LinAlgError as exc:
            raise CameraCapabilityError("Camera intrinsics must be invertible") from exc
        self._camera_rays = wp.empty(
            (len(cameras), height, width, 2), dtype=wp.vec3, device=self.model.device
        )
        self._camera_clipping = wp.array(
            clipping, dtype=wp.vec2, device=self.model.device
        )
        wp.launch(
            _pinhole_rays_from_intrinsics,
            dim=(len(cameras), height, width),
            inputs=[
                wp.array(inverse, dtype=wp.mat33, device=self.model.device),
                self._camera_clipping,
                self._camera_rays,
            ],
            device=self.model.device,
        )
        self._color_image = self._sensor.utils.create_color_image_output(
            width, height, len(cameras)
        )
        self._depth_image = self._sensor.utils.create_depth_image_output(
            width, height, len(cameras)
        )
        self._shape_image = self._sensor.utils.create_shape_index_image_output(
            width, height, len(cameras)
        )
        self._buffers_key = key

    def capture(
        self,
        cameras=None,
        *,
        env_ids=None,
        outputs=("rgb",),
    ) -> CameraBatch:
        if self._closed:
            raise RuntimeError("viewer is closed")
        if self.model is None or self._sensor is None or self._camera_state is None:
            raise RuntimeError(
                "set_model and sync_camera_mounts are required before capture"
            )
        device = wp.get_device(self.model.device)
        if not device.is_cuda:
            raise CameraCapabilityError(
                "SensorTiledCamera capture requires a CUDA Newton model"
            )
        requested = tuple(outputs)
        unsupported = set(requested).difference(
            {"rgb", "depth", "instance_id", "semantic_id"}
        )
        if unsupported:
            raise CameraCapabilityError(
                f"unsupported tiled camera outputs: {sorted(unsupported)}"
            )
        selected_cameras = self._camera_registry.resolve(cameras)
        selected_envs = self._camera_registry.env_selection(env_ids)
        self._prepare_buffers(selected_cameras)

        state = self._camera_state
        if self.model.shape_count:
            self.model.bvh_refit_shapes(state)
        if state.particle_q is not None and state.particle_count:
            self.model.bvh_refit_particles(state)
        # SensorTiledCamera expects [camera, world, 7], while registry exports
        # public batch metadata as [world, camera, 7].
        world_poses = self._camera_registry.world_poses(selected_cameras)
        camera_transforms = wp.array(
            np.transpose(world_poses, (1, 0, 2)),
            dtype=wp.transform,
            device=self.model.device,
        )
        tint_particles = bool(
            "rgb" in requested
            and self._particle_colors is not None
            and state.particle_q is not None
            and state.particle_count
        )
        needs_shape_indices = tint_particles or bool(
            {"instance_id", "semantic_id"}.intersection(requested)
        )
        _prepare_deformable_triangle_mesh(self._sensor, state)
        self._sensor.update(
            state,
            camera_transforms,
            self._camera_rays,
            color_image=self._color_image if "rgb" in requested else None,
            depth_image=self._depth_image,
            shape_index_image=self._shape_image if needs_shape_indices else None,
        )
        if tint_particles:
            self._particle_color_grid.build(
                state.particle_q,
                self._particle_color_query_radius,
            )
            wp.launch(
                _tint_particle_pixels,
                dim=self._color_image.shape,
                inputs=(
                    self._particle_color_grid.id,
                    state.particle_q,
                    self.model.particle_radius,
                    self.model.particle_world,
                    self._particle_colors,
                    camera_transforms,
                    self._camera_rays,
                    self._depth_image,
                    self._shape_image,
                    self._color_image,
                    self._particle_color_query_radius,
                ),
                device=self.model.device,
            )

        wp.launch(
            _clip_camera_hits,
            dim=self._depth_image.shape,
            inputs=[
                self._camera_clipping,
                self._depth_image,
                self._color_image,
                self._shape_image,
                "rgb" in requested,
                needs_shape_indices,
            ],
            device=self.model.device,
        )

        rgb = None
        if "rgb" in requested:
            rgba = self._sensor.utils.to_rgba_from_color(self._color_image).numpy()
            rgb = _rgb_from_flat_rgba(
                rgba,
                world_count=self.model.world_count,
                camera_count=len(selected_cameras),
            )
            rgb = rgb[selected_envs]
        depth = (
            np.ascontiguousarray(self._depth_image.numpy()[selected_envs])
            if "depth" in requested
            else None
        )
        raw_shape_indices = (
            self._shape_image.numpy()[selected_envs] if needs_shape_indices else None
        )
        instance_id = (
            np.ascontiguousarray(raw_shape_indices.astype(np.int32))
            if "instance_id" in requested
            else None
        )
        semantic_id = (
            np.ascontiguousarray(
                _semantic_from_shape_indices(
                    raw_shape_indices,
                    self._shape_semantic_ids,
                )
            )
            if "semantic_id" in requested
            else None
        )
        return CameraBatch(
            rgb=rgb,
            depth=depth,
            instance_id=instance_id,
            semantic_id=semantic_id,
            semantic_labels=self._semantic_labels,
            camera_names=tuple(
                self._camera_registry.spec(camera).name for camera in selected_cameras
            ),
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

    def log_state(self, state: newton.State):
        self.sync_camera_mounts(state)

    def end_frame(self):
        return None

    def log_mesh(self, *args, **kwargs):
        return None

    def log_instances(self, *args, **kwargs):
        return None

    def log_lines(self, *args, **kwargs):
        return None

    def log_points(self, *args, **kwargs):
        return None

    def log_array(self, *args, **kwargs):
        return None

    def log_scalar(self, *args, **kwargs):
        return None

    def apply_forces(self, state: newton.State):
        return None

    def close(self):
        self._closed = True
        self._sensor = None
        self._camera_state = None


def build_tiled_camera_viewer(**kwargs) -> TiledCameraViewer:
    return TiledCameraViewer(**kwargs)
