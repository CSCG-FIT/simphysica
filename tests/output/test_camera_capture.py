from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from simphysica.output import (
    CameraCapabilityError,
    CameraSpec,
    CudaArrayView,
    RendererViewer,
    TiledCameraViewer,
)
from simphysica.output.camera import CameraRegistry, CameraViewerMixin
from simphysica.output.gl import RealtimeViewerGL
from simphysica.output.tiled_camera import (
    _pinhole_rays_from_intrinsics,
    _prepare_deformable_triangle_mesh,
    _rgb_from_flat_rgba,
    _semantic_from_shape_indices,
    _tint_particle_pixels,
    _vertical_fov_radians,
)


def test_tiled_rays_respect_both_focal_lengths_skew_and_the_principal_point():
    intrinsic = np.array([[5, 0.3, 1.2], [0, 4, 2.4], [0, 0, 1]], np.float32)
    rays = wp.empty((1, 4, 6, 2), dtype=wp.vec3, device="cpu")
    wp.launch(
        _pinhole_rays_from_intrinsics,
        dim=(1, 4, 6),
        inputs=[
            wp.array(np.linalg.inv(intrinsic)[None], dtype=wp.mat33, device="cpu"),
            wp.array([[0.0, 10.0]], dtype=wp.vec2, device="cpu"),
            rays,
        ],
        device="cpu",
    )
    values = rays.numpy()[0]
    for y in range(4):
        for x in range(6):
            expected = np.linalg.solve(
                intrinsic.astype(float), [x + 0.5, y + 0.5, 1]
            ) * [1, -1, -1]
            expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(values[y, x, 1], expected, atol=1e-7)
    np.testing.assert_array_equal(values[:, :, 0], 0)


def test_deformable_mesh_compatibility_uses_only_public_camera_api():
    class CurrentSensor:
        def __init__(self):
            self.synced_state = None

        def sync_transforms(self, state):
            self.synced_state = state

    sensor = CurrentSensor()
    state = object()

    _prepare_deformable_triangle_mesh(sensor, state)

    assert sensor.synced_state is state


@pytest.mark.parametrize(
    "near,far", [(float("nan"), 1), (0.001, float("inf")), (0.1, 0.01)]
)
def test_camera_clipping_rejects_invalid_ranges(near, far):
    with pytest.raises(ValueError, match="clipping range"):
        CameraSpec(
            name="camera",
            width=32,
            height=24,
            position=(0, 0, 0),
            orientation=(0, 0, 0, 1),
            near=near,
            far=far,
        )


def test_tiled_clipping_reveals_farther_geometry_and_preserves_camera_depth():
    import newton

    if not wp.is_cuda_available():
        pytest.skip("CUDA tiled cameras are unavailable")
    builder = newton.ModelBuilder()
    shape = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, is_visible=True)
    for name, distance in (("near", 0.04), ("far", 0.20)):
        body = builder.add_body(
            xform=wp.transform([0, 0, -distance - 0.001], wp.quat_identity()),
            is_kinematic=True,
        )
        builder.add_shape_box(
            body=body, hx=0.02, hy=0.02, hz=0.001, cfg=shape, label=name
        )
    model = builder.finalize(device="cuda:0")
    viewer = TiledCameraViewer(enable_shadows=False)
    viewer.set_model(model)
    try:
        for name, near, far in (
            ("close", 0.001, 1.0),
            ("behind", 0.05, 1.0),
            ("clipped", 0.05, 0.10),
        ):
            viewer.add_camera(
                CameraSpec(
                    name=name,
                    width=32,
                    height=24,
                    position=(0, 0, 0),
                    orientation=(0, 0, 0, 1),
                    near=near,
                    far=far,
                    intrinsics=(30, 0, 16, 0, 30, 12, 0, 0, 1),
                )
            )
        viewer.sync_camera_mounts(model.state())
        result = viewer.capture(outputs=("rgb", "depth", "instance_id"))
        # Centre pixel rays have x=y=0.5/30: convert ray distance to optical Z.
        norm = np.sqrt(1 + 2 * (0.5 / 30) ** 2)
        np.testing.assert_allclose(
            result.depth[0, :2, 12, 16] / norm, [0.04, 0.20], atol=2e-6
        )
        assert result.instance_id[0, 0, 12, 16] == 0
        assert result.instance_id[0, 1, 12, 16] == 1
        assert result.depth[0, 2, 12, 16] == 0
        assert result.instance_id[0, 2, 12, 16] == -1
        np.testing.assert_array_equal(result.rgb[0, 2, 12, 16], 0)
    finally:
        viewer.close()


def test_fixed_camera_intrinsics_and_extrinsics_are_batched_by_environment():
    registry = CameraRegistry(
        2, np.asarray([[0.0, 0.0, 0.0], [10.0, 2.0, 0.0]], dtype=np.float32)
    )
    camera = registry.add(
        CameraSpec(
            name="cam_head",
            width=640,
            height=480,
            position=(0.0, -0.4, 1.3),
            orientation=(0.0, 0.0, 0.0, 1.0),
            vertical_fov_degrees=60.0,
        )
    )

    extrinsics = registry.camera_to_world([camera])
    intrinsics = registry.batch_intrinsics([camera])

    assert extrinsics.shape == (2, 1, 4, 4)
    np.testing.assert_allclose(extrinsics[0, 0, :3, 3], [0.0, -0.4, 1.3])
    np.testing.assert_allclose(extrinsics[1, 0, :3, 3], [10.0, 1.6, 1.3])
    expected_focal = 240.0 / np.tan(np.deg2rad(30.0))
    np.testing.assert_allclose(intrinsics[:, 0, 0, 0], expected_focal)
    np.testing.assert_allclose(intrinsics[:, 0, 1, 1], expected_focal)
    np.testing.assert_allclose(intrinsics[:, 0, :2, 2], [[320.0, 240.0]] * 2)


def test_wrist_camera_follows_body_pose_and_local_mount():
    registry = CameraRegistry(1, np.zeros((1, 3), dtype=np.float32))
    camera = registry.add(
        CameraSpec(
            name="cam_left_wrist",
            width=64,
            height=48,
            position=(1.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
            mount_body_ids=(0,),
        )
    )
    half_sqrt = np.sqrt(0.5)
    body_q = np.asarray(
        [[1.0, 2.0, 3.0, 0.0, 0.0, half_sqrt, half_sqrt]],
        dtype=np.float32,
    )
    state = SimpleNamespace(body_q=wp.array(body_q, dtype=wp.transform))

    registry.sync_mounts(state)

    pose = registry.world_poses([camera])[0, 0]
    np.testing.assert_allclose(pose[:3], [1.0, 3.0, 3.0], atol=1.0e-6)
    np.testing.assert_allclose(pose[3:], [0.0, 0.0, half_sqrt, half_sqrt], atol=1.0e-6)
    expected_rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        registry.camera_to_world([camera])[0, 0, :3, :3],
        expected_rotation,
        atol=1.0e-6,
    )


def test_camera_registry_rejects_duplicate_names_and_bad_mount_count():
    registry = CameraRegistry(2, np.zeros((2, 3), dtype=np.float32))
    spec = CameraSpec(
        name="cam_head",
        width=64,
        height=48,
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
    )
    registry.add(spec)

    with pytest.raises(ValueError, match="duplicate"):
        registry.add(spec)
    with pytest.raises(ValueError, match="one body id"):
        registry.add(
            CameraSpec(
                name="cam_wrist",
                width=64,
                height=48,
                position=(0.0, 0.0, 0.0),
                orientation=(0.0, 0.0, 0.0, 1.0),
                mount_body_ids=(0,),
            )
        )


def test_tiled_camera_uses_explicit_focal_length_and_unflattens_rgba():
    spec = CameraSpec(
        name="cam_head",
        width=6,
        height=4,
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        intrinsics=(5.0, 0.0, 3.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0),
    )
    assert _vertical_fov_radians(spec) == pytest.approx(2.0 * np.arctan(0.5))

    flat = np.arange(2 * 3 * 4 * 6 * 4, dtype=np.uint8).reshape(6, 4, 6, 4)
    rgb = _rgb_from_flat_rgba(flat, world_count=2, camera_count=3)
    assert rgb.shape == (2, 3, 4, 6, 3)
    np.testing.assert_array_equal(rgb[1, 2], flat[5, ..., :3])


def test_shape_indices_map_to_semantics_with_background_for_misses():
    shape_indices = np.asarray([[[[0, 1, np.iinfo(np.uint32).max]]]], dtype=np.uint32)
    semantic = _semantic_from_shape_indices(
        shape_indices,
        np.asarray([3, 7], dtype=np.int32),
    )

    assert semantic.dtype == np.int32
    np.testing.assert_array_equal(semantic, [[[[3, 7, 0]]]])


def test_camera_semantic_registry_validates_lookup_and_labels():
    class FakeViewer(CameraViewerMixin):
        def __init__(self):
            self._configure_camera_api()

    viewer = FakeViewer()
    viewer.set_shape_semantics([1, 2, 1], ("background", "block", "robot"))

    np.testing.assert_array_equal(viewer._shape_semantic_ids, [1, 2, 1])
    assert viewer._semantic_labels == ("background", "block", "robot")
    with pytest.raises(ValueError, match="background"):
        viewer.set_shape_semantics([0], ("none",))


def test_viewer_gl_capture_contract_wraps_public_get_frame_without_stepping():
    class FakeGL(CameraViewerMixin):
        capture = RealtimeViewerGL.capture

        def __init__(self):
            self._configure_camera_api()
            self.calls = 0

        def get_frame(self, *, render_ui):
            assert render_ui is False
            self.calls += 1
            image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
            return SimpleNamespace(numpy=lambda: image)

    viewer = FakeGL()
    camera = viewer.add_camera(
        CameraSpec(
            name="cam_head",
            width=6,
            height=4,
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
        )
    )
    viewer.set_physics_metadata(12, 0.48)

    first = viewer.capture([camera])
    second = viewer.capture([camera])

    assert first.rgb.shape == (1, 1, 4, 6, 3)
    assert first.rgb.dtype == np.uint8
    assert first.physics_frame == second.physics_frame == 12
    assert first.timestamp == second.timestamp == 0.48
    assert viewer.calls == 2

    with pytest.raises(CameraCapabilityError, match="only supports RGB"):
        viewer.capture([camera], outputs=("depth",))


def test_renderer_capture_uses_registered_camera_and_latest_readback():
    class FakeRenderer:
        def __init__(self):
            self.camera = None
            self.rgba = np.arange(4 * 6 * 4, dtype=np.uint8).reshape(4, 6, 4)

        def set_camera_lookat(self, **kwargs):
            self.camera = kwargs

        def readback_rgba(self):
            return self.rgba

    viewer = object.__new__(RendererViewer)
    viewer.width = 6
    viewer.height = 4
    viewer.renderer = FakeRenderer()
    viewer._active_camera = None
    viewer._has_rendered_frame = False
    viewer._configure_camera_api()
    camera = viewer.add_camera(
        CameraSpec(
            name="cam_head",
            width=6,
            height=4,
            position=(1.0, 2.0, 3.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
            intrinsics=(5.0, 0.0, 3.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0),
        )
    )
    viewer.set_physics_metadata(7, 0.028)
    viewer.activate_camera(camera)

    np.testing.assert_allclose(viewer.renderer.camera["eye"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(viewer.renderer.camera["center"], [1.0, 2.0, 2.0])
    np.testing.assert_allclose(viewer.renderer.camera["up"], [0.0, 1.0, 0.0])
    assert viewer.renderer.camera["fov_y_degrees"] == pytest.approx(
        np.degrees(2.0 * np.arctan(0.5))
    )
    with pytest.raises(RuntimeError, match="render one frame"):
        viewer.capture([camera])

    viewer._has_rendered_frame = True
    capture = viewer.capture([camera])

    assert capture.rgb.shape == (1, 1, 4, 6, 3)
    np.testing.assert_array_equal(capture.rgb[0, 0], viewer.renderer.rgba[..., :3])
    assert capture.camera_names == ("cam_head",)
    assert capture.physics_frame == 7
    assert capture.timestamp == 0.028
    viewer.sync_camera_mounts(None)
    with pytest.raises(RuntimeError, match="render one frame"):
        viewer.capture([camera])


def test_renderer_camera_contract_rejects_unsupported_capture_shapes():
    viewer = object.__new__(RendererViewer)
    viewer.width = 6
    viewer.height = 4
    viewer.renderer = SimpleNamespace(set_camera_lookat=lambda **kwargs: None)
    viewer._active_camera = None
    viewer._has_rendered_frame = False
    viewer._configure_camera_api(num_envs=2)
    camera = viewer.add_camera(
        CameraSpec(
            name="cam_head",
            width=6,
            height=4,
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
        )
    )

    with pytest.raises(CameraCapabilityError, match="exactly one"):
        viewer.capture([camera], env_ids=[0, 1])
    with pytest.raises(CameraCapabilityError, match="only supports RGB"):
        viewer.capture([camera], env_ids=[0], outputs=("depth",))


def test_renderer_gpu_static_appearance_is_read_once_and_rejects_buffer_changes():
    viewer = object.__new__(RendererViewer)
    viewer._gpu_static_input_keys = {}
    value = object()

    def view(ptr):
        return CudaArrayView(
            ptr=ptr,
            device="cuda:0",
            cuda_id=0,
            dtype="vec3f",
            shape=(2,),
            strides=(12,),
            lanes=3,
            itemsize=12,
            logical_shape=(2, 3),
            logical_strides=(12, 4),
            contiguous=True,
        )

    assert (
        viewer._static_cuda_input_value("shapes", "colors", view(100), value) is value
    )
    assert viewer._static_cuda_input_value("shapes", "colors", view(100), value) is None
    with pytest.raises(RuntimeError, match="source buffer changed"):
        viewer._static_cuda_input_value("shapes", "colors", view(200), value)


def test_renderer_gpu_updates_flush_only_after_all_streams_are_registered():
    calls = []
    viewer = object.__new__(RendererViewer)
    viewer.renderer = SimpleNamespace(
        set_instance_transforms_cuda=lambda *args: calls.append(("instances", args)),
        set_points_cuda=lambda *args: calls.append(("points", args)),
    )
    viewer._pending_gpu_updates = {
        "shape": {
            "kind": "instances",
            "first_instance": 3,
            "count": 2,
            "xform_ptr": 100,
            "xform_stride": 28,
            "scale_ptr": 200,
            "scale_stride": 12,
        },
        "particles": {
            "kind": "points",
            "first_instance": 8,
            "count": 4,
            "point_ptr": 300,
            "point_stride": 12,
            "radius_ptr": 400,
            "radius_stride": 4,
            "uniform_radius": 0.1,
        },
    }

    viewer._flush_gpu_updates()

    assert calls == [
        ("instances", (3, 2, 100, 28, 200, 12)),
        ("points", (8, 4, 300, 12, 400, 4, 0.1)),
    ]
    assert viewer._pending_gpu_updates == {}


def test_tiled_camera_viewer_is_concrete_and_requires_synced_model_for_capture():
    viewer = TiledCameraViewer()

    with pytest.raises(RuntimeError, match="set_model"):
        viewer.capture()


def test_particle_hit_pixels_use_registered_per_particle_color():
    positions = wp.array([[0.0, 0.0, -1.0]], dtype=wp.vec3, device="cpu")
    radii = wp.array([0.1], dtype=wp.float32, device="cpu")
    worlds = wp.array([0], dtype=wp.int32, device="cpu")
    colors = wp.array([[1.0, 0.5, 0.0]], dtype=wp.vec3, device="cpu")
    camera_transforms = wp.array(
        [[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=wp.transform,
        device="cpu",
    )
    camera_rays = wp.array(
        [[[[[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]]]]],
        dtype=wp.vec3,
        device="cpu",
    )
    depth = wp.array([[[[0.9]]]], dtype=wp.float32, device="cpu")
    shape = wp.array([[[[0xFFFFFFFE]]]], dtype=wp.uint32, device="cpu")
    image = wp.zeros((1, 1, 1, 1), dtype=wp.uint32, device="cpu")
    grid = wp.HashGrid(16, 16, 16, device="cpu")
    grid.build(positions, 0.125)

    wp.launch(
        _tint_particle_pixels,
        dim=image.shape,
        inputs=(
            grid.id,
            positions,
            radii,
            worlds,
            colors,
            camera_transforms,
            camera_rays,
            depth,
            shape,
            image,
            0.125,
        ),
        device="cpu",
    )

    assert int(image.numpy()[0, 0, 0, 0]) == 0xFF007FFF
