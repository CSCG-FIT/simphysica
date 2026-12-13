"""Local Newton narrow phase: analytic primitive/convex contacts and pinned parity.

Every contact is checked against float64 geometry (normal, gap and both witness
points on their analytic surfaces) and, as sets, against the unmodified Newton
1.4 CollisionPipeline in two worlds with different poses, margins and gaps.
"""

import ctypes

import newton
import numpy as np
import pytest
import trimesh
import warp as wp

from simphysica.solvers.collision_pipeline import CollisionPipeline

FIELDS = ("point0", "point1", "offset0", "offset1", "normal", "margin0", "margin1")
# (margin, gap) per world: penetrating and separated-within-gap contacts mix.
WORLD_CFG = ((0.0, 0.004), (0.001, 0.006))


def _quat(axis, angle):
    return np.array(wp.quat_from_axis_angle(wp.vec3(*axis), angle), np.float64)


def _rotate(q, v):
    return np.array(wp.quat_rotate(wp.quat(*q), wp.vec3(*v)), np.float64)


UP, ALONG_X, ALONG_Y = (
    (0, 0, 1),
    _quat((0, 1, 0), np.pi / 2),
    _quat((1, 0, 0), np.pi / 2),
)


def _layout(delta, lean):
    """Shapes (kind, size, pos, quat) and pairs (i, j, axis i->j) at gap -delta."""
    d = delta
    ident = np.array([0, 0, 0, 1.0])
    yaw = lambda a: _quat(UP, a)  # noqa: E731
    u = np.ones(3) / np.sqrt(3.0)
    shapes = [
        ("sphere", (0.05,), (0, 0, 0.05 - d), ident),
        ("box", (0.1, 0.08, 0.05), (2, 0, 0.05 - d), yaw(0.3)),
        ("hull", (0.05,) * 3, (4, 0, 0.05 - d), yaw(0.2)),
        ("sphere", (0.05,), (0, 0, 1), ident),
        ("sphere", (0.04,), tuple(np.array((0, 0, 1)) + u * (0.09 - d)), ident),
        ("box", (0.1, 0.1, 0.1), (1, 0, 1), ident),
        ("sphere", (0.05,), (1, 0, 1.15 - d), ident),
        ("box", (0.1, 0.1, 0.05), (5, 0, 1), ident),
        ("hull", (0.05,) * 3, (5, 0, 1.1 - d), yaw(0.4)),
    ]
    pairs = [(-1, 0, UP), (-1, 1, UP), (-1, 2, UP), (3, 4, u), (5, 6, UP), (7, 8, UP)]
    if not lean:
        n = len(shapes)
        shapes += [
            ("capsule", (0.04, 0.1), (1, 0, 0.04 - d), ALONG_X),
            ("cylinder", (0.06, 0.08), (3, 0, 0.08 - d), ident),
            ("capsule", (0.03, 0.1), (2, 0, 1), ALONG_X),
            ("capsule", (0.03, 0.1), (2, 0, 1.06 - d), ALONG_Y),
            ("capsule", (0.04, 0.1), (3, 0, 1), ALONG_X),
            # Beyond the end cap: Newton regularizes the segment parameter by
            # 1e-6 m^2, which biases interior projections by ~1e-5 m.
            ("sphere", (0.05,), (3.19 - d, 0, 1), ident),
            ("cylinder", (0.06, 0.08), (4, 0, 1), ident),
            ("sphere", (0.05,), (4.11 - d, 0, 1), ident),
        ]
        pairs += [(-1, n, UP), (-1, n + 1, UP), (n + 2, n + 3, UP)]
        pairs += [(n + 4, n + 5, (1, 0, 0)), (n + 6, n + 7, (1, 0, 0))]
    return shapes, pairs


def _sdf(kind, size, p):
    """Float64 signed distance of local point p."""
    if kind == "plane":
        return p[2]
    if kind == "sphere":
        return np.linalg.norm(p) - size[0]
    if kind == "capsule":
        return np.linalg.norm(p - (0, 0, np.clip(p[2], -size[1], size[1]))) - size[0]
    if kind == "cylinder":
        q = np.array((np.hypot(p[0], p[1]) - size[0], abs(p[2]) - size[1]))
    else:  # box or cube hull
        q = np.abs(p) - size
    return np.linalg.norm(np.maximum(q, 0.0)) + min(q.max(), 0.0)


def _build(lean, device):
    builder = newton.ModelBuilder(gravity=0.0)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0))
    cube = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    hull = newton.Mesh(cube.vertices, cube.faces.flatten(), maxhullvert=8)
    shapes, _ = _layout(0.0, lean)
    for margin, gap in WORLD_CFG:
        builder.begin_world()
        cfg = newton.ModelBuilder.ShapeConfig(margin=margin, gap=gap)
        for kind, size, _, _ in shapes:
            body = builder.add_body()
            if kind == "hull":
                builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
            elif kind == "box":
                builder.add_shape_box(body, hx=size[0], hy=size[1], hz=size[2], cfg=cfg)
            elif kind == "sphere":
                builder.add_shape_sphere(body, radius=size[0], cfg=cfg)
            else:
                add = getattr(builder, f"add_shape_{kind}")
                add(body, radius=size[0], half_height=size[1], cfg=cfg)
        builder.end_world()
    return builder.finalize(device=device)


def _poses(deltas, lean):
    q = []
    for w, d in enumerate(deltas):
        for _, _, pos, quat in _layout(d, lean)[0]:
            q.append([pos[0], pos[1] + 10 * w, pos[2], *quat])
    return np.array(q, np.float32)


def _rows(c):
    n = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
    ids = np.column_stack(
        (c.rigid_contact_shape0.numpy(), c.rigid_contact_shape1.numpy())
    )
    values = [
        getattr(c, "rigid_contact_" + f).numpy().reshape(len(ids), -1) for f in FIELDS
    ]
    keep = ids[:n, 0] >= 0  # overflowing primitive batches leave unwritten rows
    return ids[:n][keep], np.hstack(values)[:n][keep]


def _assert_subset(candidate, reference):
    """Each candidate row matches a distinct reference row of the same pair."""
    (bi, bv), (ai, av) = candidate, reference
    used = np.zeros(len(ai), bool)
    for key, row in zip(bi, bv, strict=True):
        error = np.where(
            np.all(ai == key, axis=1) & ~used, np.abs(av - row).max(axis=1), np.inf
        )
        k = int(np.argmin(error))
        # Same float32 algorithm; only compiler contraction may differ.
        assert error[k] <= 1e-6, (key, error[k])
        used[k] = True


def _assert_analytic(rows, model, deltas, lean):
    ids, values = rows
    body_q = _poses(deltas, lean).astype(np.float64)
    per_world = len(_layout(0.0, lean)[0])
    expect = {}
    for w, d in enumerate(deltas):
        for i, j, axis in _layout(d, lean)[1]:
            gi, gj = (0 if i < 0 else 1 + w * per_world + i), 1 + w * per_world + j
            expect[gi, gj], expect[gj, gi] = (np.array(axis), -d), (-np.array(axis), -d)
    shape = [("plane", (), -1)] + [
        (k, s, b) for b, (k, s, _, _) in enumerate(_layout(0.0, lean)[0] * len(deltas))
    ]
    margin = model.shape_margin.numpy()
    seen = set()
    for (s0, s1), v in zip(ids, values, strict=True):
        axis, gap = expect[s0, s1]
        p0, p1, n = v[0:3], v[3:6], v[12:15]
        assert np.allclose(n, axis, atol=2e-5), (s0, s1, n)
        surface = []
        for s, p, sign, m in ((s0, p0, 1, v[15]), (s1, p1, -1, v[16])):
            kind, size, body = shape[s]
            pose = body_q[body] if body >= 0 else np.array([0, 0, 0, 0, 0, 0, 1.0])
            world = pose[:3] + _rotate(pose[3:], p)
            # Body-frame point minus the margin-free effective radius = surface.
            q = world + sign * n * (m - margin[s])
            inv = pose[3:] * (-1, -1, -1, 1)
            local = _rotate(inv, q - pose[:3])
            size = np.array(size) if kind != "hull" else np.full(3, 0.05)
            assert abs(_sdf(kind, size, local)) <= 2e-5, (s0, s1, kind, local)
            surface.append(q)
        # Witnesses are 1-ulp float32 positions at metre scale; MPR stops at 1e-5.
        assert abs(np.dot(surface[1] - surface[0], n) - gap) <= 2e-5, (s0, s1)
        seen.add((s0, s1))
    assert {frozenset(k) for k in seen} == {frozenset(k) for k in expect}


def _pipelines(model, capacity):
    pipes = [
        newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=capacity),
        CollisionPipeline(model, rigid_contact_max=capacity),
    ]
    return pipes, [p.contacts() for p in pipes]


@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_contacts_match_analytic_and_pinned_newton(device, lean):
    with wp.ScopedDevice(device):
        model = _build(lean, device)
        state = model.state()
        first, second = (0.003, -0.002), (-0.001, 0.004)
        state.body_q.assign(_poses(first, lean))
        pipes, contacts = _pipelines(model, 256)
        for pipe, c in zip(pipes, contacts, strict=True):
            pipe.collide(state, c)
        ref, local = _rows(contacts[0]), _rows(contacts[1])
        assert len(ref[0]) == len(local[0]) > 0
        _assert_subset(local, ref)
        _assert_analytic(local, model, first, lean)
        if not wp.get_device(device).is_cuda:
            return
        graphs = []
        for pipe, c in zip(pipes, contacts, strict=True):
            with wp.ScopedCapture() as capture:
                pipe.collide(state, c)
            graphs.append(capture.graph)
        state.body_q.assign(_poses(second, lean))
        for graph in graphs:
            wp.capture_launch(graph)
        ref, local = _rows(contacts[0]), _rows(contacts[1])
        assert len(ref[0]) == len(local[0])
        _assert_subset(local, ref)
        _assert_analytic(local, model, second, lean)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_contact_capacity_boundary(device, capfd):
    with wp.ScopedDevice(device):
        model = _build(False, device)
        state = model.state()
        state.body_q.assign(_poses((0.003, 0.002), False))
        (full_pipe, _), (full, _) = _pipelines(model, 256)
        full_pipe.collide(state, full)
        total = int(full.rigid_contact_count.numpy()[0])
        reference = _rows(full)
        for capacity in (total, total - 1):
            pipes, contacts = _pipelines(model, capacity)
            for pipe, c in zip(pipes, contacts, strict=True):
                pipe.collide(state, c)
            wp.synchronize_device()
            ref, local = _rows(contacts[0]), _rows(contacts[1])
            # Demand is still counted past capacity; rows never exceed it.
            assert int(contacts[1].rigid_contact_count.numpy()[0]) == total
            assert len(local[0]) == len(ref[0]) or capacity < total
            assert (len(local[0]) == total) == (capacity == total)
            _assert_subset(local, reference)
        ctypes.CDLL(None).fflush(None)  # Warp's CPU printf is buffered C stdio
        out = capfd.readouterr().out
        # One warning from Newton's and one from the local verification kernel.
        assert out.count(f"Contact buffer overflowed {total} > {total - 1}") == 2
