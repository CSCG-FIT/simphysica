from types import SimpleNamespace

import newton
import numpy as np
import pytest
from PIL import Image

from simphysica.output.renderer import RendererViewer


@pytest.mark.parametrize("file_backed", [False, True])
def test_texture_survives_mesh_registration_and_instance_appearance(
    tmp_path, file_backed
):
    calls = []

    def register(*args, **kwargs):
        calls.append(kwargs)
        return len(calls)

    viewer = object.__new__(RendererViewer)
    viewer.renderer = SimpleNamespace(add_mesh=register)
    viewer._mesh_handles = {}
    viewer._mesh_sources = {}
    viewer._mesh_textures = {}
    viewer._texture_directory = None
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    pixels[0, :] = [255, 0, 0]
    pixels[1, :] = [0, 255, 0]
    texture = pixels
    if file_backed:
        texture = tmp_path / "texture.png"
        Image.fromarray(pixels).save(texture)
        texture = str(texture)
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    try:
        viewer.log_mesh(
            "triangle", np.zeros((3, 3)), np.array([0, 1, 2]), uvs=uv, texture=texture
        )
        viewer._mesh_handle_for_appearance_values("triangle", [0.5, 1, 1], 0.2, 0.3)
        assert len(calls) == 2
        for call in calls:
            assert "texcoords0" in call, "UVs were silently discarded"
            np.testing.assert_array_equal(call["texcoords0"], uv)
            np.testing.assert_array_equal(
                np.asarray(Image.open(call["material"]["base_color_texture"])), pixels
            )
        assert calls[0]["material"]["base_color"] == [1.0, 1.0, 1.0]
        np.testing.assert_allclose(
            calls[1]["material"]["base_color"], [0.21404114, 1.0, 1.0], atol=1e-7
        )
        assert calls[1]["material"]["roughness"] == 0.2
    finally:
        if viewer._texture_directory is not None:
            viewer._texture_directory.cleanup()


def test_untextured_mesh_keeps_legacy_binding_support():
    calls = []
    viewer = object.__new__(RendererViewer)
    viewer.renderer = SimpleNamespace(
        add_mesh=lambda *args, **kw: calls.append(kw) or 0
    )
    viewer._mesh_handles = {}
    viewer._mesh_sources = {}
    viewer._mesh_textures = {}
    viewer.log_mesh("plain", np.zeros((3, 3)), np.array([0, 1, 2]))
    np.testing.assert_allclose(calls[0]["base_color"], [0.4479884] * 3, atol=1e-7)


def test_textured_mesh_rejects_missing_uvs_before_upload():
    viewer = object.__new__(RendererViewer)
    viewer.renderer = SimpleNamespace(
        add_mesh=lambda *args, **kwargs: pytest.fail("must not upload")
    )
    viewer._mesh_handles = {}
    with pytest.raises(ValueError, match="one UV pair per vertex"):
        viewer.log_mesh(
            "invalid",
            np.zeros((3, 3)),
            np.array([0, 1, 2]),
            texture=np.zeros((2, 2, 3), dtype=np.uint8),
        )


def test_newton_display_color_is_converted_to_linear_for_renderer():
    calls = []
    viewer = object.__new__(RendererViewer)
    viewer.renderer = SimpleNamespace(
        add_mesh=lambda *args, **kw: calls.append(kw) or 0
    )
    viewer._mesh_handles = {}
    viewer._mesh_sources = {}
    viewer._mesh_textures = {}
    viewer.log_mesh(
        "gray", np.zeros((3, 3)), np.array([0, 1, 2]), color=(0.5, 0.5, 0.5)
    )
    # IEC sRGB transfer: display gray 0.5 corresponds to linear-light 0.21404114.
    np.testing.assert_allclose(calls[0]["base_color"], [0.21404114] * 3, atol=1e-7)


def test_shell_geometry_expands_uvs_with_each_vertex_pair():
    viewer = object.__new__(RendererViewer)
    newton.viewer.ViewerBase.__init__(viewer)
    captured = []
    viewer.log_mesh = lambda *args, **kwargs: captured.append((args, kwargs))
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    mesh = newton.Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [0, 1, 2],
        uvs=uv,
        normals=[[0, 0, 1]] * 3,
        compute_inertia=False,
        texture=np.ones((2, 2, 3), dtype=np.uint8) * 255,
    )
    viewer.log_geo("shell", newton.GeoType.MESH, (1.0, 1.0, 1.0), 0.01, False, mesh)
    args, kwargs = captured[0]
    points = args[1].numpy()
    actual_uv = kwargs.get("uvs", args[4] if len(args) > 4 else None).numpy()
    actual_normals = kwargs.get("normals", args[3] if len(args) > 3 else None).numpy()
    assert len(points) == len(actual_uv) == len(actual_normals) == 6
    np.testing.assert_array_equal(actual_uv, np.repeat(uv, 2, axis=0))
    np.testing.assert_array_equal(actual_normals, [[0, 0, 1], [0, 0, -1]] * 3)


def test_remeshed_hull_does_not_use_stale_uvs_or_modify_source():
    viewer = object.__new__(RendererViewer)
    newton.viewer.ViewerBase.__init__(viewer)
    captured = []
    viewer.log_mesh = lambda *args, **kwargs: captured.append((args, kwargs))
    mesh = newton.Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [0, 1, 2],
        uvs=[[0, 0], [1, 0]],
        compute_inertia=False,
        texture=np.ones((2, 2, 3), dtype=np.uint8) * 255,
    )
    with pytest.warns(UserWarning, match="3 vertices but 2 UVs"):
        viewer.log_geo(
            "hull", newton.GeoType.CONVEX_MESH, (1.0, 1.0, 1.0), 0.0, True, mesh
        )
    assert captured[0][1]["uvs"] is None
    assert captured[0][1]["texture"] is None
    assert mesh.texture is not None and len(mesh.uvs) == 2
