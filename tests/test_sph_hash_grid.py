"""A compact wrapping hash table must retain distant-neighbour correctness."""

import numpy as np
import pytest


def test_compact_grid_matches_domain_sized_grid():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA")
    from simphysica.solvers.sph_warp import WCSPHParams, WCSPHSolver

    device = "cuda:3" if wp.get_cuda_device_count() > 3 else "cuda:0"
    cluster = np.stack(
        np.meshgrid(*([np.arange(5) * 0.017] * 3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    # Separate clusters deliberately alias buckets in a compact hash table.
    points = np.concatenate(
        [cluster + offset for offset in ([0, 0, 0], [0.64, 0, 0], [-0.64, 0, 0.64])]
    ).astype(np.float32)
    params = WCSPHParams(
        particle_size=0.02, lower_bound=(-1, -1, -1), upper_bound=(1, 1, 1)
    )
    compact = WCSPHSolver(points, params, device=device)
    reference = WCSPHSolver(points, params, device=device)
    reference.grid = wp.HashGrid(50, 50, 50, device=device)
    for _ in range(40):
        compact.substep(0.0002)
        reference.substep(0.0002)
    # Candidate order can change float32 accumulation, but the neighbour set
    # and physical evolution must agree to small floating-point tolerances.
    np.testing.assert_allclose(
        compact.positions_numpy(), reference.positions_numpy(), atol=2e-6, rtol=0
    )
    np.testing.assert_allclose(
        compact.velocities_numpy(), reference.velocities_numpy(), atol=2e-5, rtol=0
    )
    np.testing.assert_allclose(
        compact.rho.numpy(), reference.rho.numpy(), atol=0.02, rtol=0
    )
