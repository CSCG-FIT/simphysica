"""Cached pressure geometry agrees with the original traversal, including overflow."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from simphysica.solvers.sph_iisph import IISPHParams, IISPHSolver


@pytest.mark.gpu
@pytest.mark.parametrize("spacing", [0.0028, 0.0007])
def test_pressure_cache_and_overflow_preserve_iterations(spacing):
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    xyz = (
        np.stack(np.meshgrid(*([np.arange(6) * spacing] * 3), indexing="ij"), axis=-1)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    params = IISPHParams(
        particle_size=0.003,
        fixed_iterations=6,
        gravity=(0.0, 0.0, 0.0),
        gamma=0.0,
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
    )
    ref = IISPHSolver(xyz, params, device="cuda:0")
    opt = IISPHSolver(xyz, replace(params, neighbor_cache=True), device="cuda:0")
    rng = np.random.default_rng(17)
    v = rng.normal(0, 0.01, xyz.shape).astype(np.float32)
    ref.v.assign(v)
    opt.v.assign(v)
    for _ in range(4):
        ref.substep(0.0001)
        opt.substep(0.0001)
        for name in ("p", "rho", "x", "v"):
            # Identical operation and neighbour order; permit only float32 rounding.
            np.testing.assert_allclose(
                getattr(opt, name).numpy(),
                getattr(ref, name).numpy(),
                rtol=2e-6,
                atol=1e-7,
            )
        assert opt.last_iterations == ref.last_iterations == 6
    assert bool(np.max(opt.neighbor_count.numpy()) > 128) == (spacing < 0.001)
