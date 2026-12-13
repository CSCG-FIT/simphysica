import os
import sys
from pathlib import Path

import numpy as np
import pytest

from simphysica.output.renderer import (
    RendererImportError,
    RendererViewer,
    _load_simoptica_renderer,
    _resolve_renderer_root,
)


@pytest.mark.parametrize("override", [False, True])
def test_simoptica_loader_sets_shader_dir_and_preserves_override(
    tmp_path, monkeypatch, override
):
    """_load_simoptica_renderer adds _bin/Release and respects explicit SIMOPTICA_SHADER_DIR."""
    binary = tmp_path / "_bin" / "Release"
    binary.mkdir(parents=True)
    (binary / "simoptica.py").write_text("# mock simoptica module\n", encoding="utf-8")
    if override:
        monkeypatch.setenv("SIMOPTICA_SHADER_DIR", "/custom/shaders")
    else:
        monkeypatch.delenv("SIMOPTICA_SHADER_DIR", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "simoptica", raising=False)
    try:
        mod = _load_simoptica_renderer(tmp_path)
        assert mod.__name__ == "simoptica"
        expected = "/custom/shaders" if override else str(tmp_path / "shaders")
        assert os.environ["SIMOPTICA_SHADER_DIR"] == expected
    finally:
        sys.modules.pop("simoptica", None)
        if not override:
            os.environ.pop("SIMOPTICA_SHADER_DIR", None)


def test_simoptica_loader_missing_binaries_raises(tmp_path):
    with pytest.raises(RendererImportError, match="SimOptica binaries not found"):
        _load_simoptica_renderer(tmp_path)


def test_resolve_renderer_root_prefers_simoptica_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMOPTICA_ROOT", str(tmp_path / "custom_simoptica"))
    assert _resolve_renderer_root() == Path(tmp_path / "custom_simoptica")
    assert _resolve_renderer_root(tmp_path / "explicit") == Path(tmp_path / "explicit")


def test_renderer_viewer_rejects_gpu_resident_mode(tmp_path):
    with pytest.raises(NotImplementedError, match="gpu_resident=True"):
        RendererViewer(
            width=64,
            height=64,
            renderer_root=tmp_path,
            gpu_resident=True,
            show_window=False,
        )


def test_simoptica_renderer_viewer_real_gpu_smoke():
    """Smoke-test RendererViewer end-to-end against a built SimOptica module if available."""
    import warp as wp

    root = _resolve_renderer_root()
    if not (root / "_bin" / "Release").exists():
        pytest.skip(f"SimOptica binaries not built under {root / '_bin' / 'Release'}")
    viewer = RendererViewer(
        width=128,
        height=96,
        renderer_root=root,
        dlss=False,
        accum_frames=1,
        window_backend="vulkan",
        show_window=False,
        camera_eye=(0.0, 0.0, 2.5),
        camera_center=(0.0, 0.0, 0.0),
        camera_up=(0.0, 1.0, 0.0),
    )
    try:
        viewer.end_frame()
        empty_rgba = viewer.readback_rgba().copy()

        pts = np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            dtype=np.float32,
        )
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        viewer.log_mesh("quad", pts, idx, color=(0.2, 0.7, 0.4))
        xforms = wp.array(
            [wp.transform((0.0, 0.0, 0.0), wp.quat_identity())],
            dtype=wp.transform,
            device="cpu",
        )
        viewer.log_instances("quad_inst", "quad", xforms, None, None, None)
        viewer.end_frame()
        rgba = viewer.readback_rgba()
        assert rgba.shape == (96, 128, 4)
        assert rgba.dtype == np.uint8
        assert int(rgba[..., 3].min()) == 255
        assert not np.array_equal(rgba[..., :3], empty_rgba[..., :3])
    finally:
        viewer.close()
