"""Reduced brush invariants; CPU/GPU agreement at float32 raster precision."""

import numpy as np
import pytest
import warp as wp

from simphysica.runtime import BrushConfig, BrushSimulation


def trajectory(brush, depth=0.003, tilt=0.0, count=30):
    axis = [np.sin(tilt), 0, np.cos(tilt)]
    for x in np.linspace(0.012, 0.045, count):
        brush.step([x, 0.032, -depth], axis, 0.01)
    return brush.opacity_numpy()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_pressure_spread_lift_and_ink_bounds(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required for GPU brush")
    cfg = BrushConfig(shape=(128, 128))
    with BrushSimulation(cfg, device=device) as brush:
        narrow = trajectory(brush, 0.0003)
        brush.reset()
        broad = trajectory(brush, 0.005)
        assert np.sum(broad > 0.01) > np.sum(narrow > 0.01) * 1.7
        assert np.isfinite(broad).all() and broad.min() >= 0 and broad.max() <= 1
        wet_before = brush.state_numpy()["wetness"]
        for x in np.linspace(0.045, 0.06, 10):
            brush.step([x, 0.032, 0.01], [0, 0, 1], 0.01)
        np.testing.assert_array_equal(brush.opacity_numpy(), broad)
        np.testing.assert_array_equal(brush.state_numpy()["wetness"], wet_before)


def test_history_tilt_and_reset_are_observable():
    with BrushSimulation(BrushConfig(shape=(128, 128)), device="cpu") as brush:
        first = trajectory(brush)
        state = brush.state_numpy()
        assert np.max(np.linalg.norm(state["bend_m"], axis=1)) > 0.0003
        brush.step([0.045, 0.032, -0.003], [0, 0, 1], 0.01)
        assert np.max(np.linalg.norm(brush.state_numpy()["bend_m"], axis=1)) > 0
        brush.reset()
        np.testing.assert_array_equal(trajectory(brush), first)
        brush.reset()
        tilted = trajectory(brush, tilt=0.5)
        assert not np.allclose(first, tilted)


def test_cpu_gpu_alignment_and_no_airborne_bridge():
    if not wp.is_cuda_available():
        pytest.skip("CUDA required for alignment")
    outputs = []
    for device in ["cpu", "cuda:0"]:
        with BrushSimulation(BrushConfig(shape=(128, 128)), device=device) as brush:
            trajectory(brush)
            brush.step([0.04, 0.05, 0.01], [0, 0, 1], 0.01)
            brush.step([0.04, 0.055, -0.003], [0, 0, 1], 0.01)
            outputs.append(brush.opacity_numpy())
            assert np.max(outputs[-1][:, 85:94]) == 0
    # Differing CPU/GPU exp implementations and fused multiply-add are float32.
    np.testing.assert_allclose(outputs[0], outputs[1], atol=2e-5, rtol=2e-4)


def test_invalid_input_does_not_advance_and_closed_state_is_inaccessible():
    with pytest.raises(ValueError):
        BrushConfig(pixels_per_m=-1)
    brush = BrushSimulation(BrushConfig(shape=(32, 32)), device="cpu")
    with pytest.raises(ValueError):
        brush.step([0, 0, -0.001], [0, 0, 2], 0.01)
    assert brush.frame == 0
    brush.close()
    with pytest.raises(RuntimeError):
        brush.opacity_numpy()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_ink_loading_and_depletion_control_marks(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required for GPU ink loading")
    marks = []
    for loading in [0.0, 0.12, 1.0]:
        with BrushSimulation(
            BrushConfig(shape=(128, 128), initial_ink=loading), device=device
        ) as brush:
            before = brush.state_numpy()["wetness"]
            mark = trajectory(brush)
            after = brush.state_numpy()["wetness"]
            assert np.all(after <= before) and np.all(after >= 0)
            if loading:
                assert np.all(after < before)
            marks.append(mark.sum())
            brush.reset()
            np.testing.assert_array_equal(brush.state_numpy()["wetness"], before)
    assert marks[0] == 0
    assert 0 < marks[1] < marks[2] * 0.3
    for invalid in [-0.1, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            BrushConfig(initial_ink=invalid)
