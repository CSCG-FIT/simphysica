"""Local segmented SAP candidates and contacts against the pinned Newton pipeline."""

from itertools import combinations
from math import cos, pi, sin

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig
from simphysica.runtime.simulation_world import SimulationWorld
from simphysica.solvers import collision_sap


def _fixture(device):
    builder = newton.ModelBuilder(gravity=0.0)
    # Two shared static spheres occur in multiple segments. Never emit them
    # twice (or at all, when the immovable-pair policy is disabled).
    owners, half, positions, immovable = [], [], [], []

    def add(x, group=1, *, static=False, kinematic=False, box=False):
        p = (x, 0.0, 0.0)
        pose = wp.transform(p, wp.quat_identity())
        body = -1 if static else builder.add_body(xform=pose, is_kinematic=kinematic)
        cfg = newton.ModelBuilder.ShapeConfig(gap=0, margin=0, collision_group=group)
        args = dict(
            body=body, cfg=cfg, xform=pose if static else wp.transform_identity()
        )
        h = (0.5, 0.0625, 0.125) if box else (0.125,) * 3
        if box:
            idx = builder.add_shape_box(hx=h[0], hy=h[1], hz=h[2], **args)
        else:
            idx = builder.add_shape_sphere(radius=h[0], **args)
        owners.append(body)
        half.append(h)
        positions.append(p)
        immovable.append(static or kinematic)
        return idx

    add(0.0, static=True)
    add(-0.1875, group=-3, static=True)
    for i in range(2):
        builder.begin_world()
        add(0.25, box=True)
        add(0.6875)
        add(-0.0625, group=2, kinematic=True)
        add(0.1875, group=-3)
        builder.end_world()
    builder.add_shape_collision_filter_pair(1, 2)
    model = builder.finalize(device=device)
    return model, np.array(owners), np.array(half), np.array(positions), immovable


def _expected(bounds, positions, worlds, groups, flags, immovable, include):
    pairs = []
    for i, j in combinations(range(len(worlds)), 2):
        if not (flags[i] & flags[j] & int(newton.ShapeFlags.COLLIDE_SHAPES)):
            continue
        if worlds[i] != worlds[j] and min(worlds[i], worlds[j]) >= 0:
            continue
        a, b = groups[i], groups[j]
        if not a or not b or (a == b if min(a, b) < 0 else a != b):
            continue
        if (i, j) == (1, 2) or (not include and immovable[i] and immovable[j]):
            continue
        if np.all(np.abs(positions[i] - positions[j]) <= bounds[i] + bounds[j]):
            pairs.append((i, j))
    return pairs


def _candidates(pipeline):
    n = int(pipeline.broad_phase_pair_count.numpy()[0])
    return sorted(map(tuple, pipeline.broad_phase_shape_pairs.numpy()[:n]))


def _contacts(contacts):
    n = int(contacts.rigid_contact_count.numpy()[0])
    # These sphere/sphere and sphere/box features yield just one point per pair.
    ids = np.stack(
        [
            contacts.rigid_contact_shape0.numpy()[:n],
            contacts.rigid_contact_shape1.numpy()[:n],
        ],
        axis=1,
    )
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    data = np.column_stack(
        [
            a.numpy()[:n]
            for a in (
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
            )
        ]
    )
    return ids[order], data[order]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_segmented_sap_candidates_through_pipeline_and_refresh(device):
    with wp.ScopedDevice(device):
        model, owners, half, initial, immovable = _fixture(device)
        cfg = PhysicsConfig(
            solver="xpbd",
            broad_phase="sap",
            include_static_kinematic_pairs=False,
            use_cuda_graph=False,
        )
        runtime = SimulationWorld(model, cfg)
        state = runtime.state
        original = state.body_q.numpy().copy()
        worlds = model.shape_world.numpy()
        groups = model.shape_collision_group.numpy().copy()
        flags = model.shape_flags.numpy().copy()
        original_flags = flags.copy()
        include = False
        for enabled in (True, False, True):
            flags[2] = original_flags[2] if enabled else 0
            model.shape_flags.assign(flags)
            runtime.refresh_collision_shapes()
            pipeline = runtime.collision_pipeline
            reference = newton.CollisionPipeline(
                model, broad_phase="sap", include_static_kinematic_pairs=include
            )
            control = reference.contacts()
            graph = None
            for wave in range(3):
                poses = original.copy()
                positions = initial.copy()
                bounds = half.copy()
                for i in (2, 6):
                    theta = [0, pi / 2, -pi / 6][(wave + int(i == 6)) % 3]
                    poses[owners[i], 3:] = [0, 0, sin(theta / 2), cos(theta / 2)]
                    bounds[i, :2] = (
                        np.array(
                            [
                                [abs(cos(theta)), abs(sin(theta))],
                                [abs(sin(theta)), abs(cos(theta))],
                            ]
                        )
                        @ half[i, :2]
                    )
                positions[3, 0] += [0.0, -0.5, 0.625][wave]
                poses[owners[3], :3] = positions[3]
                groups[7] = (1, 0, -3)[wave]
                model.shape_collision_group.assign(groups)
                state.body_q.assign(poses)
                reference.collide(state, control)
                if graph is None:
                    pipeline.collide(state, runtime.contacts)
                else:
                    wp.capture_launch(graph)
                expected = _expected(
                    bounds, positions, worlds, groups, flags, immovable, include
                )
                assert expected
                assert _candidates(pipeline) == expected
                assert _candidates(reference) == expected
                ids, data = _contacts(runtime.contacts)
                ref_ids, ref_data = _contacts(control)
                assert len(ids) and np.isfinite(data).all()
                np.testing.assert_array_equal(ids, ref_ids)
                np.testing.assert_allclose(data, ref_data, rtol=3e-6, atol=1e-6)
                if graph is None and wp.get_device(device).is_cuda:
                    with wp.ScopedCapture() as capture:
                        pipeline.collide(state, runtime.contacts)
                    graph = capture.graph


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_sap_overflow_boundary_and_global_pairs(device):
    with wp.ScopedDevice(device):
        model, *_ = _fixture(device)
        bp = newton.CollisionPipeline(model, broad_phase="sap").broad_phase
        n = model.shape_count
        lower = np.zeros((n, 3), dtype=np.float32)
        lower[1, 0] = 1.125
        upper = lower + 1.0
        gap = np.zeros(n, dtype=np.float32)
        gap[1] = 0.125
        groups = wp.array(np.ones(n, np.int32), dtype=int)
        worlds = model.shape_world.numpy()
        expected = {
            (i, j)
            for i, j in combinations(range(n), 2)
            if worlds[i] == worlds[j] or min(worlds[i], worlds[j]) < 0
        }
        inputs = (
            wp.array(lower, dtype=wp.vec3),
            wp.array(upper, dtype=wp.vec3),
            wp.array(gap, dtype=float),
            groups,
            model.shape_world,
        )
        count = wp.zeros(1, dtype=int)

        def local(pairs):
            count.zero_()
            lo, hi, gaps, group, world = inputs
            collision_sap.launch_sap(
                bp,
                lo,
                hi,
                group,
                world,
                pairs,
                count,
                shape_body=None,
                body_flags=None,
                include_static_kinematic_pairs=True,
                filter_pairs=None,
                num_filter_pairs=0,
                device=device,
                shape_gap=gaps,
            )

        buf = wp.full(len(expected) + 2, value=wp.vec2i(-19, -19), dtype=wp.vec2i)
        local(buf[1:-1])
        assert count.numpy()[0] == len(expected)
        assert set(map(tuple, buf.numpy()[1:-1])) == expected
        buf.fill_(wp.vec2i(-19, -19))
        local(buf[1:2])
        assert count.numpy()[0] == len(expected)
        assert tuple(buf.numpy()[1]) in expected
        np.testing.assert_array_equal(np.delete(buf.numpy(), 1, axis=0), -19)

        # Coincident point AABBs touch on the scan axis itself. Newton's
        # strict lower_bound excludes them before the closed Cartesian test.
        for field in inputs[:3]:
            field.zero_()
        control = newton.CollisionPipeline(model, broad_phase="sap").broad_phase
        buf.fill_(wp.vec2i(-19, -19))
        local(buf[1:-1])
        assert count.numpy()[0] == 0
        np.testing.assert_array_equal(buf.numpy(), -19)
        control.launch(*inputs, n, buf[1:-1], count)
        assert count.numpy()[0] == 0
        np.testing.assert_array_equal(buf.numpy(), -19)
