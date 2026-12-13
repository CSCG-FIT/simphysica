"""Local Newton mesh contacts: float64 plane/SDF oracles and pinned Newton output."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.solvers.collision_pipeline import CollisionPipeline

# Icosahedron bin normals and slot layout of Newton's contact reduction.
_BINS = np.array(
    newton._src.geometry.contact_reduction._ICOSAHEDRON_NORMALS, np.float32
).reshape(20, 3)
_ANGLES = np.arange(6) * (2.0 * np.pi / 6.0)


def _cube(half, n, jitter, seed):
    """Closed, outward-wound, subdivided cube with jittered vertices."""
    index, points, faces = {}, [], []

    def vertex(c):
        if c not in index:
            index[c] = len(points)
            points.append(np.array(c, float) / n * 2.0 * half - half)
        return index[c]

    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for side in (0, n):
            for i in range(n):
                for j in range(n):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[a], p[b], p[c] = side, i + di, j + dj
                        quad.append(vertex(tuple(p)))
                    if side == 0:
                        quad.reverse()
                    faces += [quad[:3], [quad[0], quad[2], quad[3]]]
    rng = np.random.default_rng(seed)
    points = np.array(points) + rng.uniform(-jitter, jitter, (len(points), 3))
    return points.astype(np.float32), np.array(faces, np.int32)


def _quat(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)]


def _rotate(q, v):
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _scene(device, worlds, *, sdf):
    builder = newton.ModelBuilder(gravity=0.0)
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.002, margin=0.0)
    builder.add_ground_plane(cfg=cfg)
    meshes = {}
    for w in range(worlds):
        verts, faces = _cube(0.05, 4, 0.0015, seed=w)
        a, b = newton.Mesh(verts, faces.ravel()), newton.Mesh(verts, faces.ravel())
        if sdf:
            for m in (a, b):
                m.build_sdf(
                    max_resolution=64, narrow_band_range=(-0.01, 0.01), margin=0.005
                )
        builder.begin_world()
        for m in (a, b):
            body = builder.add_body()
            builder.add_shape_mesh(body, mesh=m, cfg=cfg)
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
        builder.end_world()
        meshes[3 * w + 1] = meshes[3 * w + 2] = verts
    return builder.finalize(device=device), meshes


def _poses(model, wave):
    q = model.body_q.numpy().copy()
    for w in range(model.world_count):
        tilt, x = 0.03 + 0.02 * w + 0.01 * wave, 0.6 * w
        q[3 * w + 0] = np.r_[x, 0.0, 0.0495, _quat((1, 2, 0), tilt)]
        q[3 * w + 1] = np.r_[
            x + 0.096 - 0.003 * wave, 0.004, 0.06, _quat((0, 1, 3), 0.1)
        ]
        q[3 * w + 2] = np.r_[x - 0.01, 0.01, 0.118 + 0.001 * w, _quat((1, 0, 0), 0.05)]
    return q


def _contacts(contacts, model, state):
    """World points a, b and normal of every contact, sorted by shape pair."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    body, q = model.shape_body.numpy(), state.body_q.numpy().astype(float)
    pts = []
    for s, p in (
        (s0, contacts.rigid_contact_point0),
        (s1, contacts.rigid_contact_point1),
    ):
        local = p.numpy()[:n].astype(float)
        world = np.array(
            [
                _rotate(q[body[i], 3:], x) + q[body[i], :3] if body[i] >= 0 else x
                for i, x in zip(s, local)
            ]
        ).reshape(n, 3)
        pts.append(world)
    rows = np.column_stack([s0, s1, *pts, contacts.rigid_contact_normal.numpy()[:n]])
    rows = rows[np.lexsort(rows[:, ::-1].T)]
    # Edges sharing an endpoint yield copies equal up to rounding; the spatial
    # packing drops a score bit, so whether both win depends on atomic order.
    return rows[np.r_[True, np.abs(np.diff(rows, axis=0)).max(1) > 1e-6]]


def _bin(normal):
    dots = (_BINS * normal.astype(np.float32)).sum(1, dtype=np.float32)
    up = normal[1]
    lo, hi = [(5, 20), (0, 15), (15, 20), (0, 5)][(up >= 0) + 2 * (abs(up) > 0.65)]
    return lo + int(np.argmax(dots[lo:hi]))


def _reduce(points, depths, normal, local, lower, upper, res):
    """Float64 global reduction: spatial extremes, max depth and voxel winners."""
    face = _BINS[_bin(normal)].astype(float)
    ref = np.array([0.0, 1.0, 0.0]) if abs(face[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = ref - ref.dot(face) * face
    u /= np.linalg.norm(u)
    pos2 = np.column_stack([points @ u, points @ np.cross(face, u)])
    keep = {int(np.argmin(depths))}
    beta = depths < 1e-4 * np.linalg.norm(upper - lower)
    if beta.any():
        dirs = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])
        ids = np.flatnonzero(beta)
        keep |= set(ids[np.argmax(pos2[ids] @ dirs.T, axis=0)].tolist())
    rel = np.where(upper - lower > 1e-6, (local - lower) / (upper - lower), 0.0)
    v = np.clip((rel * res).astype(int), 0, res - 1)
    voxel = np.minimum(v[:, 0] + v[:, 1] * res[0] + v[:, 2] * res[0] * res[1], 99)
    for k in np.unique(voxel):
        ids = np.flatnonzero(voxel == k)
        keep.add(int(ids[np.argmin(depths[ids])]))
    return sorted(keep)


def _plane_oracle(model, state, meshes, buffered=None):
    """Mesh-vertex/plane winners; ``buffered`` restricts to reducer contents."""
    q, rows = state.body_q.numpy().astype(float), []
    lower = model.shape_collision_aabb_lower.numpy().astype(float)
    upper = model.shape_collision_aabb_upper.numpy().astype(float)
    res = model._shape_voxel_resolution.numpy()
    for shape, verts in meshes.items():
        pose = q[model.shape_body.numpy()[shape]]
        world = np.array([_rotate(pose[3:], v) for v in verts.astype(float)]) + pose[:3]
        ids = np.flatnonzero(world[:, 2] < 0.004)
        if buffered is not None:
            ids = np.array([i for i in ids if (shape, i) in buffered], int)
        if not len(ids):
            continue
        mid = world[ids] * [1.0, 1.0, 0.5]
        local = np.array(
            [_rotate(pose[3:] * [-1, -1, -1, 1], m - pose[:3]) for m in mid]
        )
        box = lower[shape], upper[shape], res[shape]
        win = ids[_reduce(mid, world[ids, 2], np.array([0, 0, -1.0]), local, *box)]
        rows += [np.r_[shape, 0, world[i], world[i] * [1, 1, 0], 0, 0, -1] for i in win]
    rows = np.array(rows)
    return rows[np.lexsort(rows[:, ::-1].T)]


def _signed_distance(verts, faces, p):
    """Exact float64 signed distance to a closed triangle mesh (winding number)."""
    a, b, c = (verts[faces[:, k]].astype(float) for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    plane = np.einsum("ij,ij->i", p - a, n)
    proj = p - plane[:, None] * n
    inside = np.ones(len(a), bool)
    edge = np.full(len(a), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("ij,ij->i", np.cross(v - u, proj - u), n) >= 0.0
        t = np.clip(np.einsum("ij,ij->i", p - u, v - u) / ((v - u) ** 2).sum(1), 0, 1)
        edge = np.minimum(edge, np.linalg.norm(p - u - t[:, None] * (v - u), axis=1))
    dist = np.where(inside, np.abs(plane), edge).min()
    r = (a - p, b - p, c - p)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in r)
    num = np.einsum("ij,ij->i", r[0], np.cross(r[1], r[2]))
    dots = [np.einsum("ij,ij->i", r[i], r[(i + 1) % 3]) for i in range(3)]
    den = la * lb * lc + dots[0] * lc + dots[1] * la + dots[2] * lb
    return -dist if abs(np.arctan2(num, den).sum()) > np.pi else dist


def _pipelines(model, **kwargs):
    local = CollisionPipeline(model, **kwargs)
    return local, newton.CollisionPipeline(model, broad_phase="sap", **kwargs)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_mesh_plane_triangle_and_sdf_contacts(device):
    with wp.ScopedDevice(device):
        sdf = wp.get_device(device).is_cuda
        model, meshes = _scene(device, 2, sdf=sdf)
        state = model.state()
        local, reference = _pipelines(model, rigid_contact_max=8192)
        out, control = local.contacts(), reference.contacts()
        faces = _cube(0.05, 4, 0.0015, 0)[1]
        graph = None
        for wave in range(3):
            state.body_q.assign(_poses(model, wave))
            reference.collide(state, control)
            if graph is None:
                local.collide(state, out)
            else:
                wp.capture_launch(graph)
            got, ref = _contacts(out, model, state), _contacts(control, model, state)
            assert len(got) > 40 and np.isfinite(got).all()
            np.testing.assert_array_equal(got[:, :2], ref[:, :2])
            np.testing.assert_allclose(got[:, 2:], ref[:, 2:], rtol=1e-5, atol=2e-6)
            plane = got[got[:, 1] == 0]
            np.testing.assert_allclose(
                plane, _plane_oracle(model, state, meshes), atol=2e-6
            )
            types = model.shape_type.numpy() == int(newton.GeoType.MESH)
            mesh_mesh = got[types[got[:, 0].astype(int)] & types[got[:, 1].astype(int)]]
            assert len(mesh_mesh) > 4
            q, body = state.body_q.numpy().astype(float), model.shape_body.numpy()
            for row in mesh_mesh:
                center, normal = 0.5 * (row[2:5] + row[5:8]), row[8:11]
                dist = (row[5:8] - row[2:5]) @ normal
                # Edge points of one mesh, sampled in the other mesh's SDF.
                errors = []
                for shape in row[:2].astype(int):
                    pose = q[body[shape]]
                    p = _rotate(pose[3:] * [-1, -1, -1, 1], center - pose[:3])
                    errors.append(abs(_signed_distance(meshes[shape], faces, p) - dist))
                tolerance = 1e-3 if sdf else 2e-5  # texture voxel 1.7 mm
                assert min(errors) < tolerance and dist < 0.004
            if graph is None and sdf:
                with wp.ScopedCapture() as capture:
                    local.collide(state, out)
                graph = capture.graph


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_reducer_buffer_capacity_boundary(device):
    with wp.ScopedDevice(device):
        model, meshes = _scene(device, 1, sdf=False)
        q = _poses(model, 0)
        q[1, :3], q[2, :3] = (0.0, 0.0, 2.0), (1.0, 0.0, 2.0)  # mesh-plane only
        state = model.state()
        state.body_q.assign(q)
        oracle = _plane_oracle(model, state, meshes)
        world = np.array([_rotate(q[0, 3:], v) for v in meshes[1].astype(float)])
        world += q[0, :3]
        count = int((world[:, 2] < 0.004).sum())
        for capacity in (count, count - 1):
            local, reference = _pipelines(
                model, rigid_contact_max=1024, max_triangle_pairs=capacity
            )
            out, control = local.contacts(), reference.contacts()
            local.collide(state, out)
            reference.collide(state, control)
            for pipeline, contacts in ((local, out), (reference, control)):
                reducer = pipeline.narrow_phase.global_contact_reducer
                # The counter records drops past the buffer capacity.
                assert reducer.capacity == capacity
                assert int(reducer.contact_count.numpy()[0]) == count
                pairs = reducer.shape_pairs.numpy()[:capacity, 0]
                vertex = reducer.contact_fingerprints.numpy()[:capacity]
                buffered = set(zip(pairs.tolist(), vertex.tolist()))
                got = _contacts(contacts, model, state)
                expected = _plane_oracle(model, state, meshes, buffered)
                np.testing.assert_allclose(got, expected, atol=2e-6)
                if capacity == count:
                    np.testing.assert_allclose(got, oracle, atol=2e-6)
