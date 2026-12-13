"""Mixed L3 ownership with elastic and fluid materials in the same Newton state."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig
from simphysica.solvers.rigid_xpbd_sph import RigidXPBDSPHSolver

DT = 1 / 512
RTOL, ATOL = 3e-5, 2e-5  # float32 velocity reconstruction and COM transforms
WATER_MASS = 0.004**3 * 998.0


def _model(device):
    b = newton.ModelBuilder(gravity=0)
    box = b.add_body(
        xform=wp.transform([-0.2, 0, 0.2], wp.quat_identity()),
        mass=1,
        inertia=np.diag([0.1, 0.1, 0.1]),
        lock_inertia=True,
    )
    b.add_shape_box(
        box,
        hx=0.05,
        hy=0.05,
        hz=0.03,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0, density=0),
    )
    b.add_soft_grid(
        pos=wp.vec3(-0.25, 0, 0.5),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=1,
        dim_y=1,
        dim_z=1,
        cell_x=0.125,
        cell_y=0.125,
        cell_z=0.125,
        density=512,
        k_mu=80,
        k_lambda=300,
        k_damp=0.01,
        edge_ke=40,
        edge_kd=1,
        particle_radius=0.01,
    )
    b.add_spring(0, 1, ke=50, kd=0.01, control=0.0)
    prefix = b.particle_count
    # Sample 0 sits inside the elastic contact radius without touching a rigid
    # shape. Independent SPH samples have no neighbors or material boundaries.
    for x in (-0.245, 0.375):
        b.add_particle((x, 0, 0.5), (0, 0, 0), WATER_MASS, radius=0.002)
    m = b.finalize(device=device)
    m.soft_contact_mu = 0.0
    return m, prefix


@pytest.mark.parametrize(
    "field", ["spring_indices", "tet_indices", "edge_indices", "tri_indices"]
)
def test_water_endpoint_is_rejected_before_flags_are_modified(field):
    from simphysica.solvers.rigid_xpbd_sph import validate_particle_partition

    model, start = _model("cpu")
    count = model.particle_count - start
    flags = model.particle_flags.numpy().copy()
    validate_particle_partition(model, start, count)
    indices = getattr(model, field)
    values = indices.numpy().copy()
    values.flat[-1] = start + 1
    indices.assign(values)
    mixed_config = PhysicsConfig(
        solver="rigid_xpbd_sph", sph_particle_start=start, sph_particle_count=count
    )
    # Constructor validation happens before either flag mutation or GPU setup.
    with pytest.raises(ValueError, match="(?i)water|SPH|fluid"):
        RigidXPBDSPHSolver(model, config=mixed_config)
    np.testing.assert_array_equal(model.particle_flags.numpy(), flags)


@pytest.mark.gpu
def test_elastic_step_and_fluid_integration_use_disjoint_particles_in_graph():
    if not wp.is_cuda_available():
        pytest.skip("CUDA is required by the mixed rigid and SPH backend")

    with wp.ScopedDevice("cuda:0"):

        def case():
            m, start = _model("cuda:0")
            particle_collision = int(newton.ShapeFlags.COLLIDE_PARTICLES)
            shape_flags = m.shape_flags.numpy().copy()
            m.shape_flags.assign(shape_flags & ~particle_collision)
            config = PhysicsConfig(
                solver="rigid_xpbd_sph",
                dt=DT,
                iterations=2,
                contact_forces=True,
                rigid_native_contacts=False,
                nconmax=32,
                sph_method="wcsph",
                sph_particle_start=start,
                sph_particle_count=2,
                sph_dt=DT / 2,
            )
            engine = RigidXPBDSPHSolver(m, config=config)
            # This one-world fixture has one box. The two water IDs form the
            # complete expected Cartesian set when the box accepts particles.
            for enabled in (False, True, False, True):
                m.shape_flags.assign(
                    shape_flags if enabled else shape_flags & ~particle_collision
                )
                engine.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                expected_pairs = (
                    {(p, 0) for p in range(start, m.particle_count)}
                    if enabled
                    else set()
                )
                actual_pairs = engine.pipeline.soft_rigid_contact_pairs.numpy()
                assert (
                    len(actual_pairs)
                    == engine.pipeline.soft_rigid_contact_pair_count
                    == len(expected_pairs)
                )
                assert set(map(tuple, actual_pairs)) == expected_pairs
            # XPBD owns exactly the elastic prefix; water never enters its model.
            assert engine.deformable_solver.model.particle_count == start
            pipeline = newton.CollisionPipeline(
                m, broad_phase="sap", rigid_contact_max=32, soft_contact_max=64
            )
            contacts = pipeline.contacts()
            engine.external_grid = True
            src, dst = m.state(), m.state()
            newton.eval_fk(m, m.joint_q, m.joint_qd, src)
            return m, start, engine, pipeline, contacts, src, dst, m.control()

        # Same model and inputs: index 0 replays a captured graph, 1 is eager.
        candidate, reference = case(), case()
        model, start, engine, _, _, _, _, _ = candidate
        rest = model.particle_q.numpy().copy()
        mass = model.particle_mass.numpy().copy()
        active_flag = int(newton.ParticleFlags.ACTIVE)
        graph = None
        for wave in range(3):
            # The elastic grid translates freely in waves 0 and 1. A deformed
            # vertex in wave 2 exercises nonzero bending/tet internal forces.
            p = rest.copy()
            p[start:, 1] += 0.001 * wave
            if wave == 2:
                # Bring only elastic node 0 into contact with the box. Water
                # stays high above it so its ballistic oracle still applies.
                p[:start] += np.array([0.03125, 0, -0.265625], dtype=np.float32)
                p[start - 1] += [0.01, -0.005, 0.005]
            v = np.zeros_like(p)
            v[start:] = [[0.0625 * (wave + 1), 0, -0.0625], [-0.03125, 0.125, 0.03125]]
            acceleration = np.array([1 + wave, -0.5, 0], np.float32)
            external = np.zeros_like(p)
            external[:start] = mass[:start, None] * acceleration
            external[start:] = [
                1.5,
                -2.0,
                4.0,
            ]  # would dominate these tiny water masses in XPBD
            outcomes = []
            for idx, (m, n, mixed, pipeline, contacts, src, dst, control) in enumerate(
                (candidate, reference)
            ):
                assert n == start
                src.particle_q.assign(p)
                src.particle_qd.assign(v)
                src.clear_forces()
                src.particle_f.assign(external)
                # A parent flag refresh must not reassign water to the elastic
                # predictor or feed it to particle-particle contact constraints.
                flags = m.particle_flags.numpy().copy()
                if wave == 1:
                    flags[start:] |= active_flag
                else:
                    flags[start:] &= ~active_flag
                m.particle_flags.assign(flags)
                pipeline.collide(src, contacts)
                mixed.prepare_substep(src)
                if idx == 0 and graph is not None:
                    wp.capture_launch(graph)
                else:
                    mixed.step(src, dst, control, contacts, DT)
                q, vel = dst.particle_q.numpy(), dst.particle_qd.numpy()
                half = DT / 2
                gravity = np.array([0, 0, -9.81])
                # Two semi-implicit SPH microsteps, no particle neighbors/walls.
                np.testing.assert_allclose(
                    vel[start:], v[start:] + gravity * DT, rtol=RTOL, atol=ATOL
                )
                expected = p[start:] + v[start:] * DT + 3 * half**2 * gravity
                np.testing.assert_allclose(q[start:], expected, rtol=0, atol=2e-6)
                if wave < 2:
                    np.testing.assert_allclose(
                        vel[:start],
                        np.broadcast_to(DT * acceleration, (start, 3)),
                        rtol=RTOL,
                        atol=ATOL,
                    )
                np.testing.assert_array_equal(src.particle_f.numpy(), external)
                w = mixed.get_coupling_wrenches().numpy()
                if wave == 2:
                    assert w[0, 2] < 0.0 and vel[0, 2] > 0.0
                else:
                    np.testing.assert_allclose(w, 0, rtol=0, atol=ATOL)
                assert np.isfinite(q).all() and np.isfinite(vel).all()
                diag = mixed.get_fluid_diagnostics()
                assert diag["sample_count"] == 2
                assert diag["density_kg_m3"]["minimum"] > 0
                np.testing.assert_allclose(
                    m.particle_mass.numpy()[start:].sum() / mixed.fluid.params.rho0,
                    2 * WATER_MASS / 998.0,
                    rtol=1e-6,
                )
                outcomes.append((q, vel, dst.body_q.numpy(), w))
                if idx == 0 and wave == 0:
                    # Warm eager allocations before capture; the runtime's SPH
                    # preparation remains eager before every subsequent replay.
                    mixed.prepare_substep(src)
                    with wp.ScopedCapture(device="cuda:0") as cap:
                        mixed.step(src, dst, control, contacts, DT)
                    graph = cap.graph
            for a, b in zip(*outcomes, strict=True):
                np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL)
