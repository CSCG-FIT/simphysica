from __future__ import annotations

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.solvers.sph_fluid import fluid_contact_settings, fluid_diagnostics
from simphysica.solvers.sph_rigid_coupling import SphRigidCoupler
from simphysica.solvers.sph_warp import WCSPHParams, WCSPHSolver


def test_approaching_water_inside_margin_has_no_force_before_touching():
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform_identity(), label="box")
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_particle(
        pos=wp.vec3(0, 0, 0.115), vel=wp.vec3(0, 0, -0.2), mass=0.001, radius=0.01
    )
    model = builder.finalize(device="cpu")
    state = model.state()
    contacts = model.collide(state)
    sph = WCSPHSolver(
        np.array([[0, 0, 0.115]], np.float32),
        WCSPHParams(lower_bound=(-0.2, -0.2, -0.2), upper_bound=(0.2, 0.2, 0.2)),
        device="cpu",
        velocities=np.array([[0, 0, -0.2]], np.float32),
    )
    coupler = SphRigidCoupler(sph, model, particle_start=0)
    assert contacts.soft_contact_count.numpy()[0] == 1
    force = coupler.compute_forces(state, contacts, 0.0001).numpy()
    np.testing.assert_array_equal(force, 0)
    np.testing.assert_array_equal(state.body_f.numpy(), 0)


def test_particle_shape_contact_applies_equal_and_opposite_force():
    builder = newton.ModelBuilder()
    builder.begin_world()
    body = builder.add_body(xform=wp.transform_identity(), label="box")
    builder.add_shape_box(
        body,
        hx=0.1,
        hy=0.1,
        hz=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
    )
    builder.add_particle(
        pos=wp.vec3(0.0, 0.0, 0.105),
        vel=wp.vec3(),
        mass=0.001,
        radius=0.01,
    )
    builder.end_world()
    model = builder.finalize(device="cpu")
    state = model.state()
    contacts = model.collide(state)
    sph = WCSPHSolver(
        np.asarray([[0.0, 0.0, 0.105]], dtype=np.float32),
        WCSPHParams(
            particle_size=0.01,
            lower_bound=(-1.0, -1.0, -1.0),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        device="cpu",
    )
    coupler = SphRigidCoupler(sph, model, particle_start=0)

    state.clear_forces()
    fluid_force = coupler.compute_forces(state, contacts, 1.0e-4).numpy()[0]
    body_force = state.body_f.numpy()[0, :3]

    assert contacts.soft_contact_count.numpy()[0] == 1
    assert fluid_force[2] > 0.0
    np.testing.assert_allclose(fluid_force + body_force, 0.0, atol=1.0e-6)
    np.testing.assert_allclose(coupler.reaction_wrenches_numpy()[0, :3], body_force)


def test_particle_shape_contact_is_the_backward_euler_spring_damper():
    builder = newton.ModelBuilder()
    builder.begin_world()
    body = builder.add_body(xform=wp.transform_identity(), label="box")
    builder.add_shape_box(
        body,
        hx=0.1,
        hy=0.1,
        hz=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
    )
    builder.add_particle(
        pos=wp.vec3(0.0, 0.0, 0.105),
        vel=wp.vec3(),
        mass=0.001,
        radius=0.01,
    )
    builder.end_world()
    model = builder.finalize(device="cpu")
    state = model.state()
    contacts = model.collide(state)
    sph = WCSPHSolver(
        np.asarray([[0.0, 0.0, 0.105]], dtype=np.float32),
        WCSPHParams(
            particle_size=0.01,
            lower_bound=(-1.0, -1.0, -1.0),
            upper_bound=(1.0, 1.0, 1.0),
            max_velocity=None,
        ),
        device="cpu",
    )
    coupler = SphRigidCoupler(sph, model, particle_start=0)

    state.clear_forces()
    fluid_force = coupler.compute_forces(state, contacts, 1.0e-4).numpy()[0]

    # 5 mm penetration at the default 5000 N/m and 2 N s/m, solved implicitly
    # for the 0.8 g sample: m k d / (m + c dt + k dt^2) = 0.02 / 0.00105 N.
    np.testing.assert_allclose(fluid_force[2], 0.02 / 0.00105, rtol=1.0e-5)


def test_particle_shape_contact_reaction_is_limited_to_representable_impulse():
    builder = newton.ModelBuilder()
    builder.begin_world()
    body = builder.add_body(xform=wp.transform_identity(), label="box")
    builder.add_shape_box(
        body,
        hx=0.1,
        hy=0.1,
        hz=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
    )
    builder.add_particle(
        pos=wp.vec3(0.0, 0.0, 0.105),
        vel=wp.vec3(),
        mass=0.001,
        radius=0.01,
    )
    builder.end_world()
    model = builder.finalize(device="cpu")
    state = model.state()
    contacts = model.collide(state)
    params = WCSPHParams(
        particle_size=0.01,
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
        max_velocity=2.0,
    )
    sph = WCSPHSolver(
        np.asarray([[0.0, 0.0, 0.105]], dtype=np.float32),
        params,
        device="cpu",
    )
    coupler = SphRigidCoupler(sph, model, particle_start=0)
    dt = 1.0e-4

    state.clear_forces()
    fluid_force = coupler.compute_forces(state, contacts, dt).numpy()[0]
    body_force = state.body_f.numpy()[0, :3]
    maximum_representable_force = params.mass * params.max_velocity / dt

    np.testing.assert_allclose(
        np.linalg.norm(fluid_force), maximum_representable_force, rtol=1.0e-6
    )
    np.testing.assert_allclose(fluid_force + body_force, 0.0, atol=1.0e-6)


def _manual_mesh_contact_force(*, particle_only: bool) -> np.ndarray:
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_shape_mesh(
        body=-1,
        mesh=newton.Mesh(
            np.asarray(
                [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]],
                dtype=np.float32,
            ),
            np.asarray([0, 1, 2], dtype=np.int32),
            compute_inertia=False,
            is_solid=False,
        ),
        cfg=newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=not particle_only,
            has_particle_collision=True,
            is_visible=False,
            is_solid=False,
        ),
        label="surface",
    )
    builder.add_particle(
        pos=wp.vec3(0.0, 0.0, -0.005),
        vel=wp.vec3(),
        mass=0.001,
        radius=0.01,
    )
    builder.end_world()
    model = builder.finalize(device="cpu")
    state = model.state()
    contacts = SimpleNamespace(
        soft_contact_max=1,
        soft_contact_count=wp.array([1], dtype=wp.int32, device="cpu"),
        soft_contact_particle=wp.array([0], dtype=wp.int32, device="cpu"),
        soft_contact_shape=wp.array([0], dtype=wp.int32, device="cpu"),
        soft_contact_body_pos=wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device="cpu"),
        soft_contact_body_vel=wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device="cpu"),
        soft_contact_normal=wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, device="cpu"),
    )
    sph = WCSPHSolver(
        np.asarray([[0.0, 0.0, -0.005]], dtype=np.float32),
        WCSPHParams(
            particle_size=0.01,
            lower_bound=(-1.0, -1.0, -1.0),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        device="cpu",
    )
    coupler = SphRigidCoupler(sph, model, particle_start=0)

    state.clear_forces()
    return coupler.compute_forces(state, contacts, 1.0e-4).numpy()[0]


def test_particle_only_open_mesh_pushes_away_from_either_surface_side():
    fluid_force = _manual_mesh_contact_force(particle_only=True)

    assert fluid_force[2] < 0.0


def test_regular_mesh_keeps_authored_contact_normal_semantics():
    fluid_force = _manual_mesh_contact_force(particle_only=False)

    assert fluid_force[2] > 0.0


def _plate_model(*, on_body: bool):
    """A particle-only square plate at z=0 (zero thickness) and one sample."""
    builder = newton.ModelBuilder()
    builder.begin_world()
    body = -1
    if on_body:
        body = builder.add_body(xform=wp.transform_identity(), label="vessel")
    builder.add_shape_mesh(
        body=body,
        mesh=newton.Mesh(
            np.asarray(
                [
                    [-0.1, -0.1, 0.0],
                    [0.1, -0.1, 0.0],
                    [0.1, 0.1, 0.0],
                    [-0.1, 0.1, 0.0],
                ],
                dtype=np.float32,
            ),
            np.asarray([0, 1, 2, 0, 2, 3], dtype=np.int32),
            compute_inertia=False,
            is_solid=False,
        ),
        cfg=newton.ModelBuilder.ShapeConfig(
            density=1000.0 if on_body else 0.0,
            has_shape_collision=False,
            has_particle_collision=True,
            is_visible=False,
            is_solid=False,
        ),
        label="wall",
    )
    builder.add_particle(
        pos=wp.vec3(0.0, 0.0, 0.0015), vel=wp.vec3(), mass=2.8e-5, radius=0.0015
    )
    builder.end_world()
    return builder.finalize(device="cpu")


def _sample_solver(position, velocity):
    return WCSPHSolver(
        np.asarray([position], dtype=np.float32),
        WCSPHParams(
            particle_size=0.003,
            lower_bound=(-1.0, -1.0, -1.0),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        device="cpu",
        velocities=np.asarray([velocity], dtype=np.float32),
    )


def test_sample_driven_through_a_particle_only_wall_stops_on_its_side():
    model = _plate_model(on_body=False)
    state = model.state()
    contacts = model.collide(state)
    sph = _sample_solver([0.0, 0.0, 0.0015], [0.0, 0.0, -6.0])
    coupler = SphRigidCoupler(sph, model, particle_start=0)
    assert contacts.soft_contact_count.numpy()[0] == 1

    coupler.compute_forces(state, contacts, 5.0e-4)
    # The step's pressure pushed the sample 3 mm down, through the plate.
    sph.x.assign(np.asarray([[0.001, 0.0, -0.0015]], dtype=np.float32))
    coupler.resolve_crossings(state, contacts, 5.0e-4)

    x, v = sph.x.numpy()[0], sph.v.numpy()[0]
    # Stopped half a radius above the plate, tangential motion kept, normal
    # velocity into the wall removed.
    np.testing.assert_allclose(x, [0.00025, 0.0, 0.00075], atol=1.0e-7)
    np.testing.assert_allclose(v, [0.0, 0.0, 0.0], atol=1.0e-6)
    assert coupler.crossings.numpy()[0] == 1


def test_wall_swept_past_a_resting_sample_carries_it_and_conserves_momentum():
    model = _plate_model(on_body=True)
    state = model.state()
    # Between the two fluid steps the vessel moved 3 mm up at 6 m/s: the
    # plate sweeps past the resting sample 1.5 mm above its old position.
    state.body_q.assign([wp.transform((0.0, 0.0, 0.003), wp.quat_identity())])
    state.body_qd.assign([wp.spatial_vector(0.0, 0.0, 6.0, 0.0, 0.0, 0.0)])
    contacts = model.collide(state)
    sph = _sample_solver([0.0, 0.0, 0.0015], [0.0, 0.0, 0.0])
    coupler = SphRigidCoupler(sph, model, particle_start=0)
    assert contacts.soft_contact_count.numpy()[0] == 1

    state.clear_forces()
    coupler.compute_forces(state, contacts, 5.0e-4)
    coupler.resolve_crossings(state, contacts, 5.0e-4)

    x, v = sph.x.numpy()[0], sph.v.numpy()[0]
    np.testing.assert_allclose(x, [0.0, 0.0, 0.00375], atol=1.0e-7)
    np.testing.assert_allclose(v, [0.0, 0.0, 6.0], atol=1.0e-5)
    # The sample's momentum change is taken from the vessel.
    body_force = state.body_f.numpy()[0, :3]
    np.testing.assert_allclose(
        body_force * 5.0e-4 + sph.params.mass * v, 0.0, atol=1.0e-9
    )
    np.testing.assert_allclose(coupler.reaction_wrenches_numpy()[0, :3], body_force)


def test_sample_moving_along_or_away_from_a_wall_is_untouched():
    model = _plate_model(on_body=False)
    state = model.state()
    contacts = model.collide(state)
    sph = _sample_solver([0.0, 0.0, 0.0015], [0.0, 0.0, 2.0])
    coupler = SphRigidCoupler(sph, model, particle_start=0)

    coupler.compute_forces(state, contacts, 5.0e-4)
    moved = np.asarray([[0.001, 0.0005, 0.0025]], dtype=np.float32)
    sph.x.assign(moved)
    coupler.resolve_crossings(state, contacts, 5.0e-4)

    np.testing.assert_array_equal(sph.x.numpy(), moved)
    np.testing.assert_allclose(sph.v.numpy()[0], [0.0, 0.0, 2.0])
    assert coupler.crossings.numpy()[0] == 0


def test_fluid_contact_margin_is_one_sample_and_overflow_is_reported():
    model = _plate_model(on_body=False)
    state = model.state()
    contacts = model.collide(state)
    sph = _sample_solver([0.0, 0.0, 0.0015], [0.0, 0.0, 0.0])
    settings = fluid_contact_settings(sph, 10_000)
    # One sample size: a capped sample moves at most half of it per step.
    assert settings["soft_contact_margin"] == pytest.approx(sph.params.particle_size)
    assert settings["soft_contact_max"] == 160_000

    coupler = SphRigidCoupler(sph, model, particle_start=0)
    coupler.compute_forces(state, contacts, 5.0e-4)
    assert coupler.contact_peak.numpy()[0] == 1
    assert coupler.contact_capacity == contacts.soft_contact_max
    assert fluid_diagnostics(sph, "wcsph", coupler)["contacts"] == {
        "peak": 1,
        "capacity": contacts.soft_contact_max,
    }
    # A count above the buffer means contacts were dropped: never silently.
    coupler.contact_peak.assign([contacts.soft_contact_max + 5])
    with pytest.warns(RuntimeWarning, match="overflowed"):
        fluid_diagnostics(sph, "wcsph", coupler)


def _resting_sample(mass, *, friction=None, mu=0.0, velocity=(0.0, 0.0, 0.0)):
    """One water sample on a static box top, coupled like the SPH backends."""
    from simphysica.solvers.sph_rigid_coupling import SphRigidCouplingParams

    radius = (mass / 998.0) ** (1 / 3) / 2
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_shape_box(
        -1, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=mu)
    )
    position = (0.0, 0.0, 0.1 + 0.9 * radius)
    builder.add_particle(
        pos=wp.vec3(*position), vel=wp.vec3(*velocity), mass=mass, radius=radius
    )
    builder.end_world()
    model = builder.finalize(device="cpu")
    sph = WCSPHSolver(
        np.asarray([position], dtype=np.float32),
        WCSPHParams(
            particle_size=2 * radius,
            lower_bound=(-1.0, -1.0, -1.0),
            upper_bound=(1.0, 1.0, 1.0),
            max_velocity=None,
        ),
        device="cpu",
        velocities=np.asarray([velocity], dtype=np.float32),
    )
    params = SphRigidCouplingParams(
        contact_stiffness=100.0, contact_damping=0.02, friction=friction
    )
    return model, sph, SphRigidCoupler(sph, model, particle_start=0, params=params)


def _settle(model, sph, coupler, steps, dt=5.0e-4):
    state = model.state()
    speeds = []
    for _ in range(steps):
        state.particle_q.assign(sph.x.numpy())
        state.particle_qd.assign(sph.v.numpy())
        contacts = model.collide(state)
        force = coupler.compute_forces(state, contacts, dt).numpy()
        v = sph.v.numpy() + dt * (force / sph.params.mass + [0.0, 0.0, -9.81])
        sph.v.assign(v)
        sph.x.assign(sph.x.numpy() + dt * v)
        speeds.append(float(np.linalg.norm(v)))
    return np.asarray(speeds), sph.x.numpy()[0]


@pytest.mark.parametrize("mass", [8.1e-6, 2.8e-5])  # 2 mm (C2) and 3 mm (F1) samples
def test_resting_sample_settles_at_the_sph_fluid_step(mass):
    # The explicit spring-damper amplified a resting 8 mg sample 2.5x per
    # 0.5 ms step (k dt^2 / m = 3.1); the implicit law is stable for both.
    model, sph, coupler = _resting_sample(mass)
    speeds, position = _settle(model, sph, coupler, 400)
    assert speeds[-100:].max() < 1.0e-4
    # It rests on the box, pressed in by its weight against the contact.
    radius = (mass / 998.0) ** (1 / 3) / 2
    assert 0.1 + 0.5 * radius < position[2] < 0.1 + radius


def test_fluid_friction_defaults_to_each_shape_material():
    # A sample sliding at 0.5 m/s stops on a mu = 0.5 surface and keeps
    # sliding on a frictionless one (the vessels' water shells).
    for mu, stopped in [(0.5, True), (0.0, False)]:
        model, sph, coupler = _resting_sample(2.8e-5, mu=mu, velocity=(0.5, 0, 0))
        _settle(model, sph, coupler, 400)
        speed = abs(float(sph.v.numpy()[0, 0]))
        assert (speed < 1.0e-3) if stopped else (speed > 0.49)
    # An explicit coupler coefficient still overrides the shapes.
    model, sph, coupler = _resting_sample(
        2.8e-5, friction=0.0, mu=0.5, velocity=(0.5, 0, 0)
    )
    _settle(model, sph, coupler, 400)
    assert abs(float(sph.v.numpy()[0, 0])) > 0.49
