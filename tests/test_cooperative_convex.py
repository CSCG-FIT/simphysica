# ruff: noqa: UP018, RUF046
"""Cooperative argmax preserves vertex identity and Newton contact geometry."""

import newton
import numpy as np
import pytest
import trimesh
import warp as wp

from simphysica.solvers.collision_pipeline import CollisionPipeline
from simphysica.solvers.cooperative_convex import cooperative_argmax


@wp.kernel
def serial_argmax(
    points: wp.array[wp.vec3], directions: wp.array[wp.vec3], out: wp.array[int]
):
    i = wp.tid()
    value = float(-1.0e10)
    index = int(0)
    for j in range(points.shape[0]):
        dot = wp.dot(points[j], directions[i])
        if dot > value:
            value = dot
            index = j
    out[i] = index


@wp.kernel
def parallel_argmax(
    points: wp.array[wp.vec3], directions: wp.array[wp.vec3], out: wp.array[int]
):
    tid = wp.tid()
    out[tid] = cooperative_argmax(points, directions[tid // 32])


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 31, 32, 33, 1920])
def test_support_vertex_and_tie_match_serial(n):
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    with wp.ScopedDevice("cuda:0"):
        rng = np.random.default_rng(83)
        points = rng.normal(size=(n, 3)).astype(np.float32)
        if n > 1:
            points[-1] = points[0] = [100, 0, 0]
        directions = rng.normal(size=(65, 3)).astype(np.float32)
        directions[:3] = [[1, 0, 0], [0, 0, 0], [-1, 0, 0]]
        vertices, dirs = (
            wp.array(points, dtype=wp.vec3),
            wp.array(directions, dtype=wp.vec3),
        )
        ref = wp.empty(len(directions), dtype=int)
        actual = wp.empty(len(directions) * 32, dtype=int)
        wp.launch(serial_argmax, len(directions), inputs=[vertices, dirs, ref])
        wp.launch(
            parallel_argmax,
            len(directions) * 32,
            inputs=[vertices, dirs, actual],
            block_dim=64,
        )
        np.testing.assert_array_equal(actual.numpy(), np.repeat(ref.numpy(), 32))
        assert ref.numpy()[1] == 0


def contacts(c):
    n = int(c.rigid_contact_count.numpy()[0])
    ids = np.column_stack(
        (c.rigid_contact_shape0.numpy()[:n], c.rigid_contact_shape1.numpy()[:n])
    )
    values = np.column_stack(
        (
            c.rigid_contact_point0.numpy()[:n],
            c.rigid_contact_point1.numpy()[:n],
            c.rigid_contact_normal.numpy()[:n],
        )
    )
    return ids, values


@pytest.mark.gpu
@pytest.mark.parametrize("full_support", [False, True])
def test_large_hull_contacts_match_after_motion_and_graph_replay(full_support):
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    with wp.ScopedDevice("cuda:0"):
        shape = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.0001, margin=0.0)
        builder.add_ground_plane(cfg=cfg)
        builder.add_shape_box(
            -1,
            xform=wp.transform([0, 0, 0.3], wp.quat_identity()),
            hx=0.1,
            hy=0.1,
            hz=0.1,
            cfg=cfg,
        )
        if full_support:
            builder.add_shape_capsule(
                -1,
                xform=wp.transform([0.3, 0.3, 0.3], wp.quat_identity()),
                radius=0.08,
                half_height=0.1,
                cfg=cfg,
            )
        body = builder.add_body()
        builder.add_shape_convex_hull(
            body,
            mesh=newton.Mesh(
                shape.vertices, shape.faces.flatten(), maxhullvert=len(shape.vertices)
            ),
            cfg=cfg,
        )
        model = builder.finalize(device="cuda:0")
        state = model.state()
        pipe = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=128)
        pipe.narrow_phase.block_dim = 64
        pipe.narrow_phase.total_num_threads = 4096
        local = CollisionPipeline(
            model,
            rigid_contact_max=128,
            block_dim=64,
            num_threads=4096,
            cooperative=True,
        )
        assert local.cooperative
        ref, opt = pipe.contacts(), local.contacts()
        pipe.collide(state, ref)
        with wp.ScopedCapture() as reference:
            pipe.collide(state, ref)
        local.collide(state, opt)
        with wp.ScopedCapture() as candidate:
            local.collide(state, opt)
        for xyz, angle in [
            ([0.18, 0, 0.3], 0.0),
            ([0.201, 0, 0.3], 0.0),
            ([0.18, 0.04, 0.31], 0.3),
            ([0.8, 0, -0.01], 0.7),
            ([0.37, 0.3, 0.3], 0.2),
        ]:
            q = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)
            state.body_q.assign(np.array([[*xyz, *q]], np.float32))
            wp.capture_launch(reference.graph)
            wp.capture_launch(candidate.graph)
            ai, av = contacts(ref)
            bi, bv = contacts(opt)
            assert len(ai) == len(bi)
            for key in set(map(tuple, ai)):
                x = av[np.all(ai == key, axis=1)]
                y = bv[np.all(bi == key, axis=1)]
                assert len(x) == len(y)
                for row in x:
                    error = np.max(np.abs(y - row), axis=1)
                    index = int(np.argmin(error))
                    # Float32 compiler rounding; no change to physical tolerances.
                    assert error[index] <= 1e-6
                    y = np.delete(y, index, axis=0)
