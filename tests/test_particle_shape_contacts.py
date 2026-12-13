"""Particle/shape soft contacts: candidates, distances, normals and capacity.

Boxes, Z cylinders, triangle meshes and convex hulls (both box-shaped, so the
float64 box SDF is their exact oracle) in two worlds plus global shapes, with
shape margins, disabled shapes, inactive particles and motion. Each result is
checked against the oracle and against Newton 1.4's ``create_soft_contacts``.
"""

import newton
import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from simphysica.solvers.collision_pipeline import CollisionPipeline
from simphysica.solvers.particle_shape_contacts import candidate_pairs

UNSURE = 2e-4  # float32 distance noise kept away from thresholds and ties
BOX, CYL, MESH, HULL = (
    (0.05, 0.04, 0.03),
    (0.03, 0.04),
    (0.04, 0.03, 0.05),
    (0.03, 0.05, 0.04),
)


def _rpy(*a):
    return wp.quat_rpy(*map(float, a))


def _box_mesh(h):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    tris = [t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))]
    return newton.Mesh(v.astype(np.float32), np.array(tris, np.int32).ravel())


def _scene(device, seed):
    rng = np.random.default_rng(seed)
    b = newton.ModelBuilder(gravity=0.0)
    cfg, tf, extents = newton.ModelBuilder.ShapeConfig, wp.transform, {}

    def box(body, xform, h, **c):
        extents[
            b.add_shape_box(body, xform=xform, hx=h[0], hy=h[1], hz=h[2], cfg=cfg(**c))
        ] = h

    def mesh(add, body, xform, h, **c):
        extents[add(body, xform=xform, mesh=_box_mesh(h), cfg=cfg(**c))] = h

    box(-1, tf((0, 0, -0.1), _rpy(0, 0, 0)), (0.3, 0.3, 0.02))  # global shape
    b.add_particle((0.0, 0.0, -0.075), (0, 0, 0), mass=1e-3, radius=0.004)  # global
    for w in range(2):
        b.begin_world()
        body = b.add_body(xform=tf((0.5 * w, 0, 0), _rpy(0.3, -0.2, 0.5 + w)))
        box(body, None, BOX, margin=0.002)
        b.add_shape_cylinder(
            body,
            xform=tf((0.09, 0, 0), _rpy(0.4, 0, 0)),
            radius=CYL[0],
            half_height=CYL[1],
        )
        mesh(b.add_shape_mesh, body, tf((0, 0.1, 0), _rpy(0, 0.3, 0)), MESH)
        mesh(
            b.add_shape_convex_hull,
            body,
            tf((0, -0.1, 0), _rpy(0, 0, 0)),
            HULL,
            margin=0.001,
        )
        box(
            body,
            tf((-0.1, 0, 0), _rpy(0, 0, 0)),
            (0.03,) * 3,
            has_particle_collision=False,
        )
        for x in rng.uniform(-0.16, 0.16, (300, 3)) + [0.5 * w, 0, 0]:
            b.add_particle(
                tuple(x), (0, 0, 0), mass=1e-3, radius=rng.uniform(0.002, 0.006)
            )
        b.end_world()
    model = b.finalize(device=device)
    flags = model.particle_flags.numpy()
    flags[1::17] &= ~int(newton.ParticleFlags.ACTIVE)
    model.particle_flags.assign(flags)
    return model, extents


def _tf(t):
    return np.asarray(t[:3], float), Rotation.from_quat(
        np.asarray(t[3:], float)
    ).as_matrix()


def _box(x, h):
    q = np.abs(x) - h
    if (q > 0).any():
        c = np.clip(x, -h, h)
        d = np.linalg.norm(x - c)
        return d, (x - c) / max(d, 1e-30), d
    i = int(np.argmax(q))
    n = np.zeros(3)
    n[i] = np.sign(x[i])
    return q[i], n, np.diff(np.sort(q))[-1]


def _cyl(x, r, hh):
    rho = np.hypot(x[0], x[1])
    radial = np.array([x[0] / max(rho, 1e-30), x[1] / max(rho, 1e-30), 0.0])
    axial = np.array([0.0, 0.0, np.sign(x[2])])
    dx, dy = rho - r, abs(x[2]) - hh
    if dx > 0 and dy > 0:
        g = radial * dx + axial * dy
        return np.linalg.norm(g), g / np.linalg.norm(g), np.inf
    n = radial if dx > dy else axial
    return max(dx, dy), n, min(abs(dx - dy), rho)


def _oracle(model, extents, state, margin):
    m = {
        k: getattr(model, k).numpy()
        for k in (
            "shape_type",
            "shape_scale",
            "shape_transform",
            "shape_body",
            "shape_flags",
            "shape_margin",
            "particle_flags",
            "particle_radius",
        )
    }
    bq, pq = state.body_q.numpy(), state.particle_q.numpy()
    rows, unsure = {}, set()
    for p, s in candidate_pairs(model):
        if not (
            m["particle_flags"][p] & 1
            and m["shape_flags"][s] & int(newton.ShapeFlags.COLLIDE_PARTICLES)
        ):
            continue
        t_bs, r_bs = _tf(m["shape_transform"][s])
        body = m["shape_body"][s]
        t_wb, r_wb = _tf(bq[body]) if body >= 0 else (np.zeros(3), np.eye(3))
        r_ws, t_ws = r_wb @ r_bs, t_wb + r_wb @ t_bs
        x = r_ws.T @ (pq[p] - t_ws)
        kind = m["shape_type"][s]
        if kind == int(newton.GeoType.CYLINDER):
            d, n, tie = _cyl(x, *m["shape_scale"][s][:2])
        else:
            d, n, tie = _box(x, np.asarray(extents[s]))
        thresh = margin + m["shape_margin"][s] + m["particle_radius"][p]
        if kind in (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH)):
            # The closest-point query radius is the threshold: deep points miss.
            tie = min(tie, abs(abs(d) - thresh))
            d = d if abs(d) < thresh else np.inf
        if min(abs(d - thresh), tie, abs(d)) < UNSURE:
            unsure.add((p, s))
        elif d < thresh:
            rows[(p, s)] = (t_bs + r_bs @ (x - n * d), r_ws @ n, abs(d))
    return rows, unsure


def _rows(c, capacity):
    n = min(int(c.soft_contact_count.numpy()[0]), capacity)
    keys = zip(c.soft_contact_particle.numpy()[:n], c.soft_contact_shape.numpy()[:n])
    vals = np.hstack(
        (c.soft_contact_body_pos.numpy()[:n], c.soft_contact_normal.numpy()[:n])
    )
    np.testing.assert_array_equal(c.soft_contact_indices.numpy()[:n, 1:], -1)
    np.testing.assert_array_equal(
        c.soft_contact_barycentric.numpy()[:n], [[1, 0, 0]] * n
    )
    np.testing.assert_array_equal(c.soft_contact_body_vel.numpy()[:n], 0.0)
    out = {(int(p), int(s)): v for (p, s), v in zip(keys, vals)}
    assert len(out) == n
    return out


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("capacity", [None, 7])
def test_soft_contacts_match_oracle_and_newton(device, pruned, capacity):
    with wp.ScopedDevice(device):
        model, extents = _scene(device, seed=11 + pruned)
        state = model.state()
        kwargs = {"soft_contact_margin": 0.01}
        if capacity:
            kwargs["soft_contact_max"] = capacity
        ref = newton.CollisionPipeline(model, **kwargs)
        np.testing.assert_array_equal(
            candidate_pairs(model), ref.soft_rigid_contact_pairs.numpy()
        )
        local = CollisionPipeline(model, prune_soft_contacts=pruned, **kwargs)
        if pruned and capacity:
            local._candidate_ids = wp.empty(2, dtype=int)  # queue overflow path
        rc, lc = ref.contacts(), local.contacts()
        limit = capacity or local.soft_contact_max
        bq0, pq0 = state.body_q.numpy(), state.particle_q.numpy()
        graph = None
        motions = [(0.0, None), (0.02, 0.004), (-0.03, None)]
        for step, (shift, margin) in enumerate(motions):
            bq, pq = bq0.copy(), pq0 + [shift / 2, 0, 0]
            bq[:, 0] += shift
            turn = Rotation.from_rotvec([0, 0, 3 * shift])
            bq[:, 3:] = (turn * Rotation.from_quat(bq0[:, 3:])).as_quat()
            state.body_q.assign(bq.astype(np.float32))
            state.particle_q.assign(pq.astype(np.float32))
            if step == 2:  # flags are read per thread: no rebuild needed
                flags = model.shape_flags.numpy()
                flags[2] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
                model.shape_flags.assign(flags)
                pflags = model.particle_flags.numpy()
                pflags[5::9] &= ~int(newton.ParticleFlags.ACTIVE)
                model.particle_flags.assign(pflags)
            ref.collide(state, rc, soft_contact_margin=margin)
            if step == 0 and device != "cpu":
                local.collide(state, lc)
                with wp.ScopedCapture() as cap:
                    local.collide(state, lc)
                graph = cap.graph
            if graph is not None and margin is None:
                wp.capture_launch(graph)
            else:
                local.collide(state, lc, soft_contact_margin=margin)
            expect, unsure = _oracle(model, extents, state, margin or 0.01)
            got, newton_rows = _rows(lc, limit), _rows(rc, limit)
            count = int(lc.soft_contact_count.numpy()[0])
            assert count == int(rc.soft_contact_count.numpy()[0])
            assert len(expect) <= count <= len(expect) + len(unsure)
            ctx = f"{device=} {pruned=} {capacity=} {step=}"
            if capacity is None:
                assert set(got) == set(newton_rows), ctx
                assert set(expect) <= set(got) <= set(expect) | unsure, ctx
            assert len(expect) > 40, ctx
            assert count > limit if capacity else len(got) == count, ctx
            for key, value in got.items():
                assert key in expect or key in unsure, (ctx, key)
                if key in expect:
                    point, normal, depth = expect[key]
                    np.testing.assert_allclose(
                        value[:3], point, rtol=0, atol=2e-6, err_msg=f"{ctx} {key}"
                    )
                    # A float32 surface offset of ~1e-7 m tilts (x - closest) / |d|.
                    tol = 1e-6 + 2e-7 / depth
                    np.testing.assert_allclose(
                        value[3:], normal, rtol=0, atol=tol, err_msg=f"{ctx} {key}"
                    )
                if key in newton_rows:
                    np.testing.assert_allclose(
                        value,
                        newton_rows[key],
                        rtol=0,
                        atol=1e-6,
                        err_msg=f"{ctx} {key}",
                    )
