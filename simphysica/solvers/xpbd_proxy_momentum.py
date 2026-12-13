# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Preserve sub-threshold proxy momentum for rigid/XPBD proxy coupling.

the local ``apply_body_deltas`` zeros speeds below 1e-4 for gradient stability.
That numerical truncation cannot be interpreted as physical contact impulse:
articulated proxies can have effective masses of millions of kilograms. This
adapter fuses the local body-delta application and micro-velocity restoration
into one kernel, keeping the correction and gyroscopic arithmetic unchanged.
Each body is independent; pose and velocity are written together without an
extra launch or reloading the same body data.
The rigid-body poses and all contact constraints remain untouched.
"""

import newton
import warp as wp

from . import xpbd_springs


@wp.kernel
def _integrate_particles(
    position: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    force: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    flags: wp.array[int],
    worlds: wp.array[int],
    gravity: wp.array[wp.vec3],
    dt: float,
    speed_limit: float,
    next_position: wp.array[wp.vec3],
    next_velocity: wp.array[wp.vec3],
):
    """Predict particle positions for XPBD (the local SolverBase conventions)."""
    i = wp.tid()
    origin = position[i]
    if (flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        # Inactive slots copy position only; the destination velocity survives.
        next_position[i] = origin
        return

    w = inv_mass[i]
    acceleration = force[i] * w + gravity[wp.max(worlds[i], 0)] * wp.step(-w)
    predicted = velocity[i] + acceleration * dt
    speed = wp.length(predicted)
    if speed > speed_limit:
        predicted *= speed_limit / speed
    next_velocity[i] = predicted
    next_position[i] = origin + predicted * dt


@wp.kernel
def _integrate_bodies(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    m: wp.array[float],
    inertia: wp.array[wp.mat33],
    inv_m: wp.array[float],
    inv_I: wp.array[wp.mat33],
    body_flags: wp.array[wp.int32],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    angular_damping: float,
    dt: float,
    body_q_new: wp.array[wp.transform],
    body_qd_new: wp.array[wp.spatial_vector],
):
    """Semi-implicit COM transport and body-frame Euler rotation for proxies.

    Rigid solver integration conventions.
    (integrate_bodies and integrate_rigid_body, Copyright 2025 The Newton
    Developers, Apache-2.0). ``m`` is part of the launch ABI; inverse mass
    and inverse inertia are the authoritative acceleration coefficients.
    """
    i = wp.tid()
    pose = body_q[i]
    twist = body_qd[i]
    if body_flags[i] & newton.BodyFlags.KINEMATIC:
        body_q_new[i] = pose
        body_qd_new[i] = twist
        return

    rotation = wp.transform_get_rotation(pose)
    wrench = body_f[i]
    omega = wp.quat_rotate_inv(rotation, wp.spatial_bottom(twist))
    moment = wp.quat_rotate_inv(rotation, wp.spatial_bottom(wrench))
    angular_acc = inv_I[i] * (moment - wp.cross(omega, inertia[i] * omega))
    spin = wp.quat_rotate(rotation, omega + angular_acc * dt)
    rot_rate = wp.quat(spin, 0.0) * rotation * 0.5
    orientation = wp.normalize(rotation + rot_rate * dt)

    acceleration = wp.spatial_top(wrench) * inv_m[i]
    acceleration += gravity[wp.max(0, body_world[i])] * wp.nonzero(inv_m[i])
    velocity = wp.spatial_top(twist) + acceleration * dt
    center = wp.transform_point(pose, body_com[i]) + velocity * dt
    origin = center - wp.quat_rotate(orientation, body_com[i])
    body_q_new[i] = wp.transform(origin, orientation)
    body_qd_new[i] = wp.spatial_vector(velocity, spin * (1.0 - angular_damping * dt))


@wp.kernel
def _apply_body_deltas_preserving_momentum(
    q_in: wp.array[wp.transform],
    qd_in: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_I: wp.array[wp.mat33],
    body_inv_m: wp.array[float],
    body_inv_I: wp.array[wp.mat33],
    deltas: wp.array[wp.spatial_vector],
    constraint_inv_weights: wp.array[float],
    dt: float,
    # outputs
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    inv_m = body_inv_m[tid]
    if inv_m == 0.0:
        q_out[tid] = q_in[tid]
        qd_out[tid] = qd_in[tid]
        return
    inv_I = body_inv_I[tid]

    tf = q_in[tid]
    delta = deltas[tid]

    v0 = wp.spatial_top(qd_in[tid])
    w0 = wp.spatial_bottom(qd_in[tid])

    p0 = wp.transform_get_translation(tf)
    q0 = wp.transform_get_rotation(tf)

    weight = 1.0
    if constraint_inv_weights:
        inv_weight = constraint_inv_weights[tid]
        if inv_weight > 0.0:
            weight = 1.0 / inv_weight

    dp = wp.spatial_top(delta) * (inv_m * weight)
    dq = wp.spatial_bottom(delta) * weight

    wb = wp.quat_rotate_inv(q0, w0)
    dwb = inv_I * wp.quat_rotate_inv(q0, dq)
    # coriolis forces delta from dwb = (wb + dwb) I (wb + dwb) - wb I wb
    tb = wp.cross(dwb, body_I[tid] * (wb + dwb)) + wp.cross(wb, body_I[tid] * dwb)
    dw1 = wp.quat_rotate(q0, dwb - dt * inv_I * tb)

    # update orientation
    q1 = q0 + 0.5 * wp.quat(dw1 * dt, 0.0) * q0
    q1 = wp.normalize(q1)

    # update position
    com = body_com[tid]
    x_com = p0 + wp.quat_rotate(q0, com)
    p1 = x_com + dp * dt
    p1 -= wp.quat_rotate(q1, com)

    q_out[tid] = wp.transform(p1, q1)

    # update linear and angular velocity
    v1 = v0 + dp
    w1 = w0 + dw1

    # Proxy momentum must include micro-velocities: never truncate at 1e-4.
    qd_out[tid] = wp.spatial_vector(v1, w1)


@wp.kernel
def _effective_inverse_inertia(
    body_flags: wp.array[wp.int32],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    effective_inv_mass: wp.array[float],
    effective_inv_inertia: wp.array[wp.mat33],
):
    i = wp.tid()
    if body_flags[i] & newton.BodyFlags.KINEMATIC:
        effective_inv_mass[i] = 0.0
        effective_inv_inertia[i] = wp.mat33(0.0)
    else:
        effective_inv_mass[i] = inv_mass[i]
        effective_inv_inertia[i] = inv_inertia[i]


@wp.kernel
def _copy_kinematic_bodies(
    body_flags: wp.array[wp.int32],
    q_in: wp.array[wp.transform],
    qd_in: wp.array[wp.spatial_vector],
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
):
    """Prescribed maximal state passes through the solve unchanged."""
    i = wp.tid()
    if body_flags[i] & newton.BodyFlags.KINEMATIC:
        q_out[i] = q_in[i]
        qd_out[i] = qd_in[i]


class ProxyMomentumXPBD:
    """XPBD with momentum-preserving micro-velocities for proxy-body coupling."""

    def __init__(
        self,
        model,
        *,
        iterations=2,
        soft_body_relaxation=0.9,
        soft_contact_relaxation=0.9,
        joint_linear_relaxation=0.7,
        joint_angular_relaxation=0.4,
        joint_linear_compliance=0.0,
        joint_angular_compliance=0.0,
        rigid_contact_relaxation=0.8,
        rigid_contact_con_weighting=True,
        angular_damping=0.0,
        enable_restitution=False,
        deterministic=None,
    ):
        self.model = model
        mode = wp.config.deterministic if deterministic is None else deterministic
        self.iterations = iterations
        self.soft_body_relaxation = soft_body_relaxation
        self.soft_contact_relaxation = soft_contact_relaxation
        self.joint_linear_relaxation = joint_linear_relaxation
        self.joint_angular_relaxation = joint_angular_relaxation
        self.joint_linear_compliance = joint_linear_compliance
        self.joint_angular_compliance = joint_angular_compliance
        self.rigid_contact_relaxation = rigid_contact_relaxation
        self.rigid_contact_con_weighting = rigid_contact_con_weighting
        self.angular_damping = angular_damping
        self.enable_restitution = enable_restitution
        self.compute_body_velocity_from_position_delta = False
        self._init_kinematic_state()
        self._particle_delta_counter = 0
        self._body_delta_counter = 0
        if model.particle_count > 1 and model.particle_grid is not None:
            with wp.ScopedDevice(model.device):
                model.particle_grid.reserve(model.particle_count)
        # Proxy bodies receive gravity through their rigid owner, never here.
        self._proxy_gravity = wp.zeros_like(model.gravity)
        self._spring_workspace = None
        self._spring_deterministic = mode

    def _init_kinematic_state(self):
        model = self.model
        if model.body_count:
            self.body_inv_mass_effective = wp.empty_like(model.body_inv_mass)
            self.body_inv_inertia_effective = wp.empty_like(model.body_inv_inertia)
            self._refresh_kinematic_state()
        else:
            self.body_inv_mass_effective = None
            self.body_inv_inertia_effective = None

    def notify_model_changed(self, flags):
        if flags & (
            newton.ModelFlags.BODY_PROPERTIES
            | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        ):
            self._refresh_kinematic_state()

    def step(self, state_in, state_out, control, contacts, dt):
        """The local particle step; other XPBD configurations are not ported."""
        if not xpbd_springs.supports_spring_step(self, state_in, state_out, contacts):
            raise ValueError(
                "ProxyMomentumXPBD: only the particle step of springs, bending "
                "edges and tetrahedra with soft contacts is implemented locally"
            )
        return xpbd_springs.step_springs(
            self, state_in, state_out, dt, contacts, control
        )

    def _refresh_kinematic_state(self):
        # Kinematic bodies follow prescribed state: zero effective inverse
        # inertia (the local SolverBase semantics, local kernel).
        model = self.model
        if model.body_count:
            wp.launch(
                _effective_inverse_inertia,
                dim=model.body_count,
                inputs=[model.body_flags, model.body_inv_mass, model.body_inv_inertia],
                outputs=[self.body_inv_mass_effective, self.body_inv_inertia_effective],
                device=model.device,
            )

    def copy_kinematic_body_state(self, model, state_in, state_out):
        if model.body_count:
            wp.launch(
                _copy_kinematic_bodies,
                dim=model.body_count,
                inputs=[model.body_flags, state_in.body_q, state_in.body_qd],
                outputs=[state_out.body_q, state_out.body_qd],
                device=model.device,
            )

    def integrate_particles(self, model, state_in, state_out, dt):
        if model.particle_count:
            wp.launch(
                _integrate_particles,
                dim=model.particle_count,
                inputs=[
                    state_in.particle_q,
                    state_in.particle_qd,
                    state_in.particle_f,
                    model.particle_inv_mass,
                    model.particle_flags,
                    model.particle_world,
                    model.gravity,
                    dt,
                    model.particle_max_velocity,
                ],
                outputs=[state_out.particle_q, state_out.particle_qd],
                device=model.device,
            )

    def integrate_bodies(self, model, state_in, state_out, dt, angular_damping=0.0):
        if model.body_count:
            wp.launch(
                _integrate_bodies,
                dim=model.body_count,
                inputs=[
                    state_in.body_q,
                    state_in.body_qd,
                    state_in.body_f,
                    model.body_com,
                    model.body_mass,
                    model.body_inertia,
                    model.body_inv_mass,
                    model.body_inv_inertia,
                    model.body_flags,
                    model.body_world,
                    self._proxy_gravity,
                    angular_damping,
                    dt,
                ],
                outputs=[state_out.body_q, state_out.body_qd],
                device=model.device,
            )

    def _apply_body_deltas(
        self,
        model,
        state_in,
        state_out,
        body_deltas: wp.array,
        dt: float,
        rigid_contact_inv_weight: wp.array = None,
    ):
        with wp.ScopedTimer("apply_body_deltas", False):
            if state_in.requires_grad:
                body_q = state_out.body_q
                body_qd = state_out.body_qd
                new_body_q = wp.clone(body_q)
                new_body_qd = wp.clone(body_qd)
                self._body_delta_counter += 1
            else:
                if self._body_delta_counter == 0:
                    body_q = state_out.body_q
                    body_qd = state_out.body_qd
                    new_body_q = state_in.body_q
                    new_body_qd = state_in.body_qd
                else:
                    body_q = state_in.body_q
                    body_qd = state_in.body_qd
                    new_body_q = state_out.body_q
                    new_body_qd = state_out.body_qd
                self._body_delta_counter = 1 - self._body_delta_counter

            wp.launch(
                kernel=_apply_body_deltas_preserving_momentum,
                dim=model.body_count,
                inputs=[
                    body_q,
                    body_qd,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                    body_deltas,
                    rigid_contact_inv_weight,
                    dt,
                ],
                outputs=[
                    new_body_q,
                    new_body_qd,
                ],
                device=model.device,
            )

            if state_in.requires_grad:
                state_out.body_q = new_body_q
                state_out.body_qd = new_body_qd

        return new_body_q, new_body_qd
