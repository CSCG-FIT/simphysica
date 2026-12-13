"""Newton OpenGL viewer with wall-clock frame pacing."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import newton.viewer
import numpy as np

from .camera import (
    CameraBatch,
    CameraCapabilityError,
    CameraViewerMixin,
    quaternion_rotate_xyzw,
)


class RealtimeViewerGL(CameraViewerMixin, newton.viewer.ViewerGL):
    """Interactive Newton viewer paced to a target wall-clock frame rate."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        target_fps: float = 60.0,
        title: str = "SimPhysica",
        headless: bool = False,
        num_frames: int | None = None,
        video_path: str | Path | None = None,
    ) -> None:
        if target_fps <= 0.0:
            raise ValueError("target_fps must be > 0")
        if num_frames is not None and num_frames <= 0:
            raise ValueError("num_frames must be > 0 when provided")
        super().__init__(width=width, height=height, vsync=True, headless=headless)
        self.renderer.set_title(title)
        self._target_frame_time = 1.0 / target_fps
        self._last_frame_time = time.perf_counter()
        self._num_frames = num_frames
        self._completed_steps = 0
        self._step_pending = False
        self._video_path = None if video_path is None else Path(video_path)
        self._video_writer = None
        self._configure_camera_api()

    def is_running(self) -> bool:
        """Run until the window closes or the configured step limit is reached."""
        within_frame_limit = (
            self._num_frames is None or self._completed_steps < self._num_frames
        )
        return within_frame_limit and super().is_running()

    def set_num_frames(self, num_frames: int | None) -> None:
        """Replace the step limit before playback begins."""
        if num_frames is not None and num_frames <= 0:
            raise ValueError("num_frames must be > 0 when provided")
        if self._completed_steps:
            raise RuntimeError("cannot replace num_frames after playback has started")
        self._num_frames = num_frames

    def should_step(self) -> bool:
        """Track actual simulation steps so paused renders do not consume the limit."""
        self._step_pending = super().should_step()
        return self._step_pending

    def set_camera_look_at(
        self,
        eye: Sequence[float],
        center: Sequence[float],
    ) -> None:
        """Set the interactive camera from a world-space eye and target."""
        self.camera.pos = self.camera._as_vec3(eye)
        self.camera.look_at(center)

    def _apply_registered_camera(self, camera_id: int) -> None:
        spec = self._camera_registry.spec(camera_id)
        pose = self._camera_registry.world_poses([camera_id], [0])[0, 0]
        forward = quaternion_rotate_xyzw(
            pose[3:], np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        )
        self.camera.pos = self.camera._as_vec3(pose[:3])
        self.camera.look_at(pose[:3] + forward)
        self.camera.fov = spec.vertical_fov_degrees
        self.camera.near = spec.near
        self.camera.far = spec.far

    def sync_camera_mounts(self, state) -> None:
        super().sync_camera_mounts(state)
        camera_ids = self._camera_registry.camera_ids
        if len(camera_ids) == 1:
            self._apply_registered_camera(camera_ids[0])

    def capture(
        self,
        cameras=None,
        *,
        env_ids=None,
        outputs=("rgb",),
    ) -> CameraBatch:
        selected_cameras = self._camera_registry.resolve(cameras)
        selected_envs = self._camera_registry.env_selection(env_ids)
        if len(selected_cameras) != 1 or selected_envs.tolist() != [0]:
            raise CameraCapabilityError(
                "ViewerGL capture supports exactly one camera in one environment"
            )
        if tuple(outputs) != ("rgb",):
            raise CameraCapabilityError("ViewerGL capture only supports RGB")
        camera = selected_cameras[0]
        spec = self._camera_registry.spec(camera)
        frame = self.get_frame(render_ui=False).numpy()
        if frame.shape != (spec.height, spec.width, 3):
            raise CameraCapabilityError(
                f"ViewerGL framebuffer {frame.shape[:2]} does not match camera "
                f"resolution {(spec.height, spec.width)}"
            )
        return CameraBatch(
            rgb=np.ascontiguousarray(frame[None, None]),
            depth=None,
            instance_id=None,
            semantic_id=None,
            semantic_labels=self._semantic_labels,
            camera_names=(spec.name,),
            env_ids=selected_envs,
            intrinsics=self._camera_registry.batch_intrinsics([camera], selected_envs),
            camera_to_world=self._camera_registry.camera_to_world(
                [camera], selected_envs
            ),
            physics_frame=self._physics_frame,
            timestamp=self._physics_timestamp,
        )

    def end_frame(self) -> None:
        super().end_frame()
        if getattr(self, "_video_path", None) is not None:
            self._write_video_frame()
        if self._step_pending:
            self._completed_steps += 1
        self._step_pending = False
        now = time.perf_counter()
        remaining = self._target_frame_time - (now - self._last_frame_time)
        if remaining > 0.0:
            time.sleep(remaining)
        self._last_frame_time = time.perf_counter()

    def _write_video_frame(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("MP4 recording requires opencv-python") from exc
        frame = np.asarray(self.get_frame(render_ui=False).numpy())
        if self._video_writer is None:
            self._video_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            self._video_writer = cv2.VideoWriter(
                str(self._video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                1.0 / self._target_frame_time,
                (width, height),
            )
            if not self._video_writer.isOpened():
                self._video_writer.release()
                self._video_writer = None
                raise RuntimeError(f"failed to open video output: {self._video_path}")
        self._video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        super().close()


def build_realtime_gl_viewer(**kwargs) -> newton.viewer.ViewerBase:
    """Construct a paced, optionally frame-limited Newton OpenGL viewer."""
    return RealtimeViewerGL(**kwargs)
