"""Two-way SPH contact response using Newton's particle-shape contacts.

Works with any fluid solver exposing ``x``, ``v``, ``n`` and ``params`` with
``mass`` and ``max_velocity`` (:class:`WCSPHSolver`, :class:`IISPHSolver`).

Particle-only triangle meshes are zero-thickness vessel walls. A penalty
contact alone cannot keep water inside them: the fluid pressure is applied
after the contact force within the same step, and once a sample centre has
crossed the wall the closest-surface push expels it on the wrong side. After
every fluid step :meth:`SphRigidCoupler.resolve_crossings` therefore stops
each sample path that crossed such a wall, relative to the moving body, on its
original side.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from .sph_iisph import IISPHSolver
from .sph_warp import WCSPHSolver


@wp.func
def _is_particle_surface(shape_type: int, flags: int):
    return (
        shape_type == wp.static(int(newton.GeoType.MESH))
        and (flags & wp.static(int(newton.ShapeFlags.COLLIDE_PARTICLES))) != 0
        and (flags & wp.static(int(newton.ShapeFlags.COLLIDE_SHAPES))) == 0
    )


@wp.kernel
def _soft_contact_forces(
    contact_count: wp.array(dtype=wp.int32),
    contact_particle: wp.array(dtype=wp.int32),
    contact_shape: wp.array(dtype=wp.int32),
    contact_body_pos: wp.array(dtype=wp.vec3),
    contact_body_vel: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=wp.int32),
    shape_type: wp.array(dtype=wp.int32),
    shape_flags: wp.array(dtype=wp.int32),
    shape_mu: wp.array(dtype=wp.float32),
    particle_radius: wp.array(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    fluid_x: wp.array(dtype=wp.vec3),
    fluid_v: wp.array(dtype=wp.vec3),
    fluid_forces: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
    reaction_wrenches: wp.array(dtype=wp.spatial_vector),
    fluid_particle_start: int,
    fluid_particle_count: int,
    contact_max: int,
    stiffness: float,
    damping: float,
    friction: float,
    particle_mass: float,
    max_particle_speed: float,
    dt: float,
    reaction_scale: float,
):
    contact_id = wp.tid()
    count = wp.min(contact_count[0], contact_max)
    if contact_id >= count:
        return

    particle_id = contact_particle[contact_id]
    local_id = particle_id - fluid_particle_start
    if local_id < 0 or local_id >= fluid_particle_count:
        return

    shape_id = contact_shape[contact_id]
    body_id = shape_body[shape_id]
    body_xform = wp.transform_identity()
    body_velocity = wp.spatial_vector()
    center_of_mass = wp.vec3()
    if body_id >= 0:
        body_xform = body_q[body_id]
        body_velocity = body_qd[body_id]
        center_of_mass = body_com[body_id]

    surface = wp.transform_point(body_xform, contact_body_pos[contact_id])
    center = wp.transform_point(body_xform, center_of_mass)
    lever = surface - center
    surface_velocity = (
        wp.spatial_top(body_velocity)
        + wp.cross(wp.spatial_bottom(body_velocity), lever)
        + wp.transform_vector(body_xform, contact_body_vel[contact_id])
    )
    normal = contact_normal[contact_id]
    surface_delta = fluid_x[local_id] - surface
    distance = wp.dot(normal, surface_delta)
    if _is_particle_surface(shape_type[shape_id], shape_flags[shape_id]):
        # Particle-only triangle meshes represent open, zero-thickness vessel
        # walls.  Their parity sign is undefined at the opening, so use the
        # closest-surface direction on either side of the wall.
        distance = wp.length(surface_delta)
        if distance > 1.0e-8:
            normal = surface_delta / distance
    gap = distance - particle_radius[particle_id]
    # Newton emits candidates throughout the soft-contact margin. Damping
    # before actual contact makes water hover above tables and vessel walls.
    if gap >= 0.0:
        return
    penetration = wp.max(-gap, 0.0)
    relative_velocity = fluid_v[local_id] - surface_velocity
    normal_speed = wp.dot(relative_velocity, normal)
    # Backward Euler for the spring-damper: m (v' - v) = dt (k (d - dt v') - c v')
    # gives the separating speed v' after the step. The explicit law was
    # unstable for light samples (k dt^2 / m = 3.1 and c dt / m = 1.2 for the
    # 8 mg samples of 2 mm water) and kept wall samples jittering at rest.
    speed_after = (particle_mass * normal_speed + dt * stiffness * penetration) / (
        particle_mass + dt * damping + dt * dt * stiffness
    )
    normal_force = wp.max(particle_mass * (speed_after - normal_speed) / dt, 0.0)
    if max_particle_speed > 0.0:
        # The WCSPH integrator enforces max_particle_speed after applying
        # external forces.  Limit the penalty response to the impulse that can
        # actually be represented by that velocity update; otherwise the
        # discarded fluid momentum is still applied to the rigid body as a
        # reaction and injects energy into light vessels.
        depenetration_speed = wp.min(penetration / dt, max_particle_speed)
        normal_delta_speed = wp.max(depenetration_speed - normal_speed, 0.0)
        normal_force = wp.min(
            normal_force,
            particle_mass * normal_delta_speed / dt,
        )

    tangential_velocity = relative_velocity - normal_speed * normal
    tangential_speed = wp.length(tangential_velocity)
    friction_force = wp.vec3()
    if tangential_speed > 1.0e-8:
        # A negative coupler friction defers to the shape's own coefficient.
        coefficient = friction
        if coefficient < 0.0:
            coefficient = shape_mu[shape_id]
        friction_limit = coefficient * normal_force
        stop_force = particle_mass * tangential_speed / dt
        friction_force = (
            -wp.min(friction_limit, stop_force) * tangential_velocity / tangential_speed
        )
    force = normal_force * normal + friction_force
    wp.atomic_add(fluid_forces, local_id, force)

    if body_id >= 0:
        body_force = -reaction_scale * force
        reaction = wp.spatial_vector(body_force, wp.cross(lever, body_force))
        wp.atomic_add(body_f, body_id, reaction)
        wp.atomic_add(reaction_wrenches, body_id, reaction)


@wp.kernel
def _stop_shell_crossings(
    contact_count: wp.array(dtype=wp.int32),
    contact_particle: wp.array(dtype=wp.int32),
    contact_shape: wp.array(dtype=wp.int32),
    shape_body: wp.array(dtype=wp.int32),
    shape_type: wp.array(dtype=wp.int32),
    shape_flags: wp.array(dtype=wp.int32),
    shape_transform: wp.array(dtype=wp.transform),
    shape_scale: wp.array(dtype=wp.vec3),
    shape_source_ptr: wp.array(dtype=wp.uint64),
    particle_radius: wp.array(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_q_start: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    x_start: wp.array(dtype=wp.vec3),
    fluid_x: wp.array(dtype=wp.vec3),
    fluid_v: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
    reaction_wrenches: wp.array(dtype=wp.spatial_vector),
    crossings: wp.array(dtype=wp.int32),
    fluid_particle_start: int,
    fluid_particle_count: int,
    contact_max: int,
    max_travel: float,
    particle_mass: float,
    dt: float,
    reaction_scale: float,
):
    contact_id = wp.tid()
    if contact_id >= wp.min(contact_count[0], contact_max):
        return
    particle_id = contact_particle[contact_id]
    local_id = particle_id - fluid_particle_start
    if local_id < 0 or local_id >= fluid_particle_count:
        return
    shape_id = contact_shape[contact_id]
    if not _is_particle_surface(shape_type[shape_id], shape_flags[shape_id]):
        return

    # The step's sample path in the wall's frame: from where the sample was,
    # relative to the wall where it was, to where it is now, relative to the
    # wall now. This covers both the fluid step and the body's own motion.
    body_id = shape_body[shape_id]
    frame_now = shape_transform[shape_id]
    frame_start = shape_transform[shape_id]
    if body_id >= 0:
        frame_now = wp.transform_multiply(body_q[body_id], frame_now)
        frame_start = wp.transform_multiply(body_q_start[body_id], frame_start)
    start = wp.transform_point(wp.transform_inverse(frame_start), x_start[local_id])
    end = wp.transform_point(wp.transform_inverse(frame_now), fluid_x[local_id])
    travel = end - start
    length = wp.length(travel)
    # Longer paths are resets or teleports, not motion through a wall.
    if length < 1.0e-9 or length > max_travel:
        return
    scale = shape_scale[shape_id]
    hit = wp.mesh_query_ray(
        shape_source_ptr[shape_id],
        wp.cw_div(start, scale),
        wp.cw_div(travel, scale),
        1.0,
    )
    if not hit.result:
        return

    # Stop on the start side, half a sample radius off the crossed face's
    # plane; the penalty contact pushes the sample back out next step.
    normal = wp.normalize(wp.cw_div(hit.normal, scale))
    approach = wp.dot(travel, normal)
    if approach > 0.0:
        normal = -normal
    else:
        approach = -approach
    clearance = 0.5 * particle_radius[particle_id]
    t_stop = wp.max(hit.t - clearance / wp.max(approach, 1.0e-9), 0.0)
    stopped = wp.transform_point(frame_now, start + t_stop * travel)
    world_normal = wp.transform_vector(frame_now, normal)

    # Inelastic in the wall's normal direction; the impulse is returned to
    # the body so that momentum stays conserved.
    wall_velocity = wp.vec3()
    lever = wp.vec3()
    if body_id >= 0:
        lever = stopped - wp.transform_point(body_q[body_id], body_com[body_id])
        body_velocity = body_qd[body_id]
        wall_velocity = wp.spatial_top(body_velocity) + wp.cross(
            wp.spatial_bottom(body_velocity), lever
        )
    velocity = fluid_v[local_id]
    normal_speed = wp.dot(velocity - wall_velocity, world_normal)
    if normal_speed < 0.0:
        velocity = velocity - normal_speed * world_normal
        if body_id >= 0:
            body_force = (
                reaction_scale * particle_mass * normal_speed / dt
            ) * world_normal
            reaction = wp.spatial_vector(body_force, wp.cross(lever, body_force))
            wp.atomic_add(body_f, body_id, reaction)
            wp.atomic_add(reaction_wrenches, body_id, reaction)
    fluid_x[local_id] = stopped
    fluid_v[local_id] = velocity
    wp.atomic_add(crossings, 0, 1)


@wp.kernel
def _track_contact_peak(
    count: wp.array(dtype=wp.int32), peak: wp.array(dtype=wp.int32)
):
    wp.atomic_max(peak, 0, count[0])


@dataclass(frozen=True)
class SphRigidCouplingParams:
    contact_stiffness: float = 5000.0
    contact_damping: float = 2.0
    # Coulomb coefficient of every fluid contact; None uses each shape's own
    # material friction (``Model.shape_material_mu``).
    friction: float | None = 0.1

    def __post_init__(self) -> None:
        if self.contact_stiffness <= 0.0 or self.contact_damping < 0.0:
            raise ValueError(
                "contact stiffness must be positive and damping non-negative"
            )
        if self.friction is not None and self.friction < 0.0:
            raise ValueError("contact friction must be non-negative")


class SphRigidCoupler:
    """Convert Newton's exact shape contacts into fluid and body forces."""

    def __init__(
        self,
        sph: WCSPHSolver | IISPHSolver,
        model,
        *,
        particle_start: int,
        params: SphRigidCouplingParams | None = None,
    ) -> None:
        if particle_start < 0 or particle_start + sph.n > model.particle_count:
            raise ValueError("fluid particle range is outside the Newton model")
        self.sph = sph
        self.model = model
        self.particle_start = int(particle_start)
        self.params = params or SphRigidCouplingParams()
        self.fluid_forces = wp.zeros(sph.n, dtype=wp.vec3, device=model.device)
        self.reaction_wrenches = wp.zeros(
            model.body_count, dtype=wp.spatial_vector, device=model.device
        )
        # Crossing test references: sample positions before the fluid step
        # and the body poses they were last checked against.
        self._x_start = wp.clone(sph.x)
        self._body_q_start = wp.clone(model.body_q)
        # Cumulative count of sample paths stopped at a particle-only wall.
        self.crossings = wp.zeros(1, dtype=wp.int32, device=model.device)
        # Largest contact count generated so far against the buffer size: a
        # count above capacity means contacts were silently dropped.
        self.contact_peak = wp.zeros(1, dtype=wp.int32, device=model.device)
        self.contact_capacity = 0

    def compute_forces(
        self,
        state,
        contacts,
        dt: float,
        *,
        reaction_scale: float = 1.0,
    ) -> wp.array:
        if dt <= 0.0:
            raise ValueError("coupling dt must be positive")
        if reaction_scale < 0.0:
            raise ValueError("reaction_scale must be non-negative")
        self.fluid_forces.zero_()
        self.reaction_wrenches.zero_()
        # The fluid step follows; resolve_crossings tests the path from here.
        wp.copy(self._x_start, self.sph.x)
        if self.sph.n == 0 or contacts.soft_contact_max == 0:
            return self.fluid_forces
        self.contact_capacity = contacts.soft_contact_max
        wp.launch(
            _track_contact_peak,
            1,
            inputs=(contacts.soft_contact_count, self.contact_peak),
            device=self.model.device,
        )
        wp.launch(
            _soft_contact_forces,
            dim=contacts.soft_contact_max,
            inputs=(
                contacts.soft_contact_count,
                contacts.soft_contact_particle,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_body_vel,
                contacts.soft_contact_normal,
                self.model.shape_body,
                self.model.shape_type,
                self.model.shape_flags,
                self.model.shape_material_mu,
                self.model.particle_radius,
                state.body_q,
                state.body_qd,
                self.model.body_com,
                self.sph.x,
                self.sph.v,
                self.fluid_forces,
                state.body_f,
                self.reaction_wrenches,
                self.particle_start,
                self.sph.n,
                contacts.soft_contact_max,
                self.params.contact_stiffness,
                self.params.contact_damping,
                -1.0 if self.params.friction is None else self.params.friction,
                self.sph.params.mass,
                (
                    0.0
                    if self.sph.params.max_velocity is None
                    else self.sph.params.max_velocity
                ),
                dt,
                reaction_scale,
            ),
            device=self.model.device,
        )
        return self.fluid_forces

    def resolve_crossings(
        self,
        state,
        contacts,
        dt: float,
        *,
        reaction_scale: float = 1.0,
    ) -> None:
        """Stop sample paths that crossed a particle-only wall this fluid step.

        Call after the fluid solver integrated the forces returned by
        :meth:`compute_forces` with the same ``contacts``. A sample can only
        cross a wall it was within the soft-contact margin of, so the step's
        contact candidates cover every crossing. The reaction impulse is added
        to ``state.body_f`` and :attr:`reaction_wrenches` like contact forces.
        """
        if dt <= 0.0:
            raise ValueError("coupling dt must be positive")
        if self.sph.n > 0 and contacts.soft_contact_max > 0:
            wp.launch(
                _stop_shell_crossings,
                dim=contacts.soft_contact_max,
                inputs=(
                    contacts.soft_contact_count,
                    contacts.soft_contact_particle,
                    contacts.soft_contact_shape,
                    self.model.shape_body,
                    self.model.shape_type,
                    self.model.shape_flags,
                    self.model.shape_transform,
                    self.model.shape_scale,
                    self.model.shape_source_ptr,
                    self.model.particle_radius,
                    state.body_q,
                    self._body_q_start,
                    state.body_qd,
                    self.model.body_com,
                    self._x_start,
                    self.sph.x,
                    self.sph.v,
                    state.body_f,
                    self.reaction_wrenches,
                    self.crossings,
                    self.particle_start,
                    self.sph.n,
                    contacts.soft_contact_max,
                    4.0 * self.sph.params.particle_size,
                    self.sph.params.mass,
                    dt,
                    reaction_scale,
                ),
                device=self.model.device,
            )
        if self.model.body_count:
            wp.copy(self._body_q_start, state.body_q)

    def reaction_wrenches_numpy(self) -> np.ndarray:
        return np.asarray(self.reaction_wrenches.numpy(), dtype=np.float32)
