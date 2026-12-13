# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""rigid rigid bodies and XPBD particles coupled through virtual proxy bodies.

Rigid bodies, joints and shapes belong to the rigid solver; elastic particles
(springs, bending edges, tetrahedra) belong to XPBD. Every body appears in the
XPBD view as a proxy with rigid effective mass; XPBD returns the proxy
momentum change to rigid one step later. No goal poses or grasp welds are
introduced by this adapter.

The step reproduces the local ``SolverCoupledProxy`` with one staggered
proxy pass (Copyright 2026 The Newton Developers, Apache-2.0), specialised
to this fixed ownership. Per call, the owners and their writes are:

1. rigid input: ``body_f = state_in.body_f + F`` (F: feedback of the previous
   step, [N, N m], world axes, about the COM); rigid writes ``state_out``
   bodies and joints from ``state_in``.
2. proxies: XPBD input bodies = rigid end pose and twist, with zero body
   force (rigid already applied gravity and external loads); particles
   ``[0, P)`` = ``state_in``. XPBD only reads particle/shape contact rows.
3. harvest: ``F = (m dv / dt, R I R^T dw / dt)`` per body, from the proxy
   twist change; ``m`` and ``I`` are the proxy inertia. ``F`` drives step 1
   of the next call and is exported as :attr:`coupling_wrenches`.
4. write-back: ``state_out`` particles ``[0, P)`` from XPBD, the remainder and
   both force arrays from ``state_in``. ``state_in`` is never written.
"""

from __future__ import annotations

import copy

import newton
import numpy as np
import warp as wp

from . import xpbd_springs
from .rigid_solver import RigidSolver
from .xpbd_proxy_momentum import ProxyMomentumXPBD


@wp.kernel(enable_backward=False)
def _proxy_bodies(
    model_flags: wp.array[wp.int32],
    model_mass: wp.array[float],
    model_inertia: wp.array[wp.mat33],
    invweight_row: wp.array[int],
    invweight_col: wp.array[int],
    invweight0: wp.array2d[wp.vec2],
    flags: wp.array[wp.int32],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
):
    """Proxy flags and inertia from rigid articulated effective inertia.

    Port of the local ``eval_rigid_coupling_effective_mass_block_kernel``
    (body endpoint at the COM) and ``ModelView.set_body_inertial_properties``.
    ``invweight0`` holds rigid (translational, rotational) inverse weights.
    """
    i = wp.tid()
    flags[i] = model_flags[i] | newton.BodyFlags.PROXY
    m = model_mass[i]
    body_inertia = model_inertia[i]
    col = invweight_col[i]
    if col >= 0:
        weight = invweight0[invweight_row[i], col]
        if weight[0] > 0.0:
            m = 1.0 / weight[0]
        if weight[1] > 0.0 and wp.abs(wp.determinant(body_inertia)) > 1.0e-30:
            # Match rigid mean angular compliance, never below free inertia.
            free = wp.trace(wp.inverse(body_inertia)) / 3.0
            body_inertia = body_inertia * wp.max(free / weight[1], 1.0)
        elif model_mass[i] > 0.0:
            body_inertia = body_inertia * wp.max(m / model_mass[i], 1.0)
    if m > 0.0:
        inv_mass[i] = 1.0 / m
        inv_inertia[i] = wp.inverse(body_inertia)
    else:
        inv_mass[i] = 0.0
        inv_inertia[i] = wp.mat33(0.0)
        body_inertia = wp.mat33(0.0)
    mass[i] = m
    inertia[i] = body_inertia


@wp.kernel(enable_backward=False)
def _rigid_force(
    external: wp.array[wp.spatial_vector],
    feedback: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = external[i] + feedback[i]


@wp.kernel(enable_backward=False)
def _sync_proxies(
    rigid_q: wp.array[wp.transform],
    rigid_qd: wp.array[wp.spatial_vector],
    proxy_q: wp.array[wp.transform],
    proxy_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    proxy_q[i] = rigid_q[i]
    proxy_qd[i] = rigid_qd[i]


@wp.kernel(enable_backward=False)
def _harvest(
    dt: float,
    qd_before: wp.array[wp.spatial_vector],
    qd_after: wp.array[wp.spatial_vector],
    proxy_q: wp.array[wp.transform],
    proxy_mass: wp.array[float],
    proxy_inertia: wp.array[wp.mat33],
    external: wp.array[wp.spatial_vector],
    feedback: wp.array[wp.spatial_vector],
    report: wp.array[wp.spatial_vector],
    body_f_out: wp.array[wp.spatial_vector],
):
    """Proxy momentum change as a wrench (the local proxy harvest)."""
    i = wp.tid()
    dv = wp.spatial_top(qd_after[i]) - wp.spatial_top(qd_before[i])
    dw = wp.spatial_bottom(qd_after[i]) - wp.spatial_bottom(qd_before[i])
    r = wp.transform_get_rotation(proxy_q[i])
    f = proxy_mass[i] * dv / dt
    tau = wp.quat_rotate(r, proxy_inertia[i] * wp.quat_rotate_inv(r, dw)) / dt
    wrench = wp.spatial_vector(f, tau)
    feedback[i] = wrench
    report[i] = wrench
    body_f_out[i] = external[i]


@wp.kernel(enable_backward=False)
def _write_particles(
    owned: int,
    soft_q: wp.array[wp.vec3],
    soft_qd: wp.array[wp.vec3],
    q_in: wp.array[wp.vec3],
    qd_in: wp.array[wp.vec3],
    f_in: wp.array[wp.vec3],
    q_out: wp.array[wp.vec3],
    qd_out: wp.array[wp.vec3],
    f_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if i < owned:
        q_out[i] = soft_q[i]
        qd_out[i] = soft_qd[i]
    else:
        q_out[i] = q_in[i]
        qd_out[i] = qd_in[i]
    f_out[i] = f_in[i]


class _ParticleShapeContacts:
    """Particle/shape rows of the runtime contact set, without its rigid rows.

    rigid owns every rigid pair. The XPBD side reads these soft rows in the
    parent particle/shape ID namespace (XPBD particles are its prefix) and
    skips rows whose particle is outside its view or inactive, or whose shape
    no longer collides with particles. Nothing here is copied or written.
    """

    rigid_contact_max = 0
    force = None

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        if name.startswith("soft_contact_") or name in {
            "device",
            "_assert_particle_only_soft_contacts",
        }:
            return getattr(self.source, name)
        raise AttributeError(name)


def _proxy_view(model, particle_count):
    """XPBD's model: particles ``[0, particle_count)`` and free proxy bodies.

    A shallow copy of the parent: arrays not replaced here are shared, and the
    particle arrays are prefix views, so particle flag edits reach XPBD
    directly. Joints are hidden (rigid owns them). Proxy flags and inertia
    are private arrays, refreshed in place by :func:`_proxy_bodies`.
    """
    view = copy.copy(model)
    if particle_count < model.particle_count:
        for name, value in vars(model).items():
            if (
                name.startswith("particle_")
                and isinstance(value, wp.array)
                and value.ndim == 1
                and value.shape[0] == model.particle_count
            ):
                setattr(view, name, value[:particle_count])
        view.particle_count = particle_count
    view.joint_count = view.joint_coord_count = view.joint_dof_count = 0
    view.articulation_count = 0
    view.body_flags = wp.empty_like(model.body_flags)
    view.body_mass = wp.empty_like(model.body_mass)
    view.body_inertia = wp.empty_like(model.body_inertia)
    view.body_inv_mass = wp.empty_like(model.body_inv_mass)
    view.body_inv_inertia = wp.empty_like(model.body_inv_inertia)
    return view


def _proxy_state(view):
    """Private XPBD state. Proxy body forces stay zero: nothing writes them."""
    state = newton.State()
    n, b, device = view.particle_count, view.body_count, view.device
    state.particle_q = wp.zeros(n, dtype=wp.vec3, device=device)
    state.particle_qd = wp.zeros(n, dtype=wp.vec3, device=device)
    state.particle_f = wp.zeros(n, dtype=wp.vec3, device=device)
    state.body_q = wp.zeros(b, dtype=wp.transform, device=device)
    state.body_qd = wp.zeros(b, dtype=wp.spatial_vector, device=device)
    state.body_f = wp.zeros(b, dtype=wp.spatial_vector, device=device)
    return state


class RigidXPBDSolver:
    """One shared Newton state and contact namespace, with bidirectional coupling.

    ``coupling_wrenches`` is a GPU array [body_count, 6], linear force first and
    torque second in world axes. It exposes actual proxy momentum feedback for
    substep safety monitoring; it is not a replacement for per-contact forces.
    """

    def __init__(self, model, *, config):
        if not wp.get_device(model.device).is_cuda:
            raise ValueError("rigid_xpbd_coupled requires a CUDA device")
        if not model.body_count or not model.particle_count:
            raise ValueError("rigid_xpbd_coupled requires rigid bodies and particles")
        self.model = model
        self.rigid_solver = RigidSolver(
            model,
            use_native_contacts=config.rigid_native_contacts,
            enable_multiccd=config.enable_multiccd,
            solver=config.constraint_solver,
            integrator=config.integrator,
            cone=config.cone,
            njmax=config.njmax,
            nconmax=config.nconmax,
            iterations=config.iterations,
            ls_iterations=config.ls_iterations,
            impratio=config.impratio,
            noslip_iterations=config.noslip_iterations,
            noslip_tolerance=config.noslip_tolerance,
            block_solve=config.block_solve,
        )
        self.particle_owned = self._deformable_particle_count(model)
        view = _proxy_view(model, self.particle_owned)
        if not (view.spring_count or view.edge_count or view.tet_count):
            raise ValueError(
                "rigid_xpbd_coupled requires springs, bending edges or tets"
            )
        self._proxy_lookup = self._rigid_body_lookup()
        self._refresh_proxy_bodies(view)
        self.deformable_solver = ProxyMomentumXPBD(
            view,
            iterations=config.iterations,
            joint_linear_relaxation=config.xpbd_joint_linear_relaxation,
            joint_angular_relaxation=config.xpbd_joint_angular_relaxation,
            rigid_contact_relaxation=config.xpbd_rigid_contact_relaxation,
            rigid_contact_con_weighting=config.xpbd_rigid_contact_con_weighting,
            angular_damping=config.xpbd_angular_damping,
        )
        self._soft_in, self._soft_out = _proxy_state(view), _proxy_state(view)
        # The step reads only particle/shape rows, never rigid ones.
        if not xpbd_springs.supports_spring_step(
            self.deformable_solver,
            self._soft_in,
            self._soft_out,
            _ParticleShapeContacts(None),
        ):
            raise ValueError("rigid_xpbd_coupled: unsupported XPBD configuration")
        device = model.device
        self._rigid_body_f = wp.zeros(
            model.body_count, dtype=wp.spatial_vector, device=device
        )
        # Lagged feedback F (solver state across steps) and its exported copy.
        self._feedback = wp.zeros_like(self._rigid_body_f)
        self.coupling_wrenches = wp.zeros_like(self._rigid_body_f)
        self._soft_contacts = None

    def _deformable_particle_count(self, model):
        return model.particle_count

    def _rigid_body_lookup(self):
        """Per Newton body: rigid (world, body) of its inverse weight, or -1."""
        rigid, model = self.rigid_solver, self.model
        rigid_bodies = rigid.rigid_body_to_model.numpy()
        rows = rigid.rigid_model.body_invweight0.shape[0]
        world = (
            np.zeros(model.body_count, dtype=np.int64)
            if rows == 1
            else model.body_world.numpy()
        )
        row = np.full(model.body_count, -1, dtype=np.int32)
        col = np.full(model.body_count, -1, dtype=np.int32)
        width = rigid.rigid_model.body_invweight0.shape[1]
        for w in range(min(rows, rigid_bodies.shape[0])):
            for c, body in enumerate(rigid_bodies[w][:width]):
                # The upstream search keeps the last matching rigid body.
                if 0 <= body < model.body_count and world[body] == w:
                    row[body], col[body] = w, c
        device = model.device
        return wp.array(row, dtype=int, device=device), wp.array(
            col, dtype=int, device=device
        )

    def _refresh_proxy_bodies(self, view):
        model = self.model
        wp.launch(
            _proxy_bodies,
            dim=model.body_count,
            inputs=[
                model.body_flags,
                model.body_mass,
                model.body_inertia,
                *self._proxy_lookup,
                self.rigid_solver.rigid_model.body_invweight0,
            ],
            outputs=[
                view.body_flags,
                view.body_mass,
                view.body_inertia,
                view.body_inv_mass,
                view.body_inv_inertia,
            ],
            device=model.device,
        )

    def _particle_contacts(self, contacts):
        if contacts is None:
            raise ValueError("rigid_xpbd_coupled requires the runtime contact set")
        if self._soft_contacts is None or self._soft_contacts.source is not contacts:
            self._soft_contacts = _ParticleShapeContacts(contacts)
        return self._soft_contacts

    def step(self, state_in, state_out, control, contacts, dt):
        model, device = self.model, self.model.device
        soft = self.deformable_solver
        soft_in, soft_out = self._soft_in, self._soft_out
        particles = self._particle_contacts(contacts)
        bodies, owned = model.body_count, self.particle_owned

        wp.launch(
            _rigid_force,
            bodies,
            inputs=[state_in.body_f, self._feedback],
            outputs=[self._rigid_body_f],
            device=device,
        )
        rigid_in = copy.copy(state_in)  # shares every array except body_f
        rigid_in.body_f = self._rigid_body_f
        self.rigid_solver.step(rigid_in, state_out, control, contacts, dt)

        wp.launch(
            _sync_proxies,
            bodies,
            inputs=[state_out.body_q, state_out.body_qd],
            outputs=[soft_in.body_q, soft_in.body_qd],
            device=device,
        )
        wp.copy(soft_in.particle_q, state_in.particle_q, count=owned)
        wp.copy(soft_in.particle_qd, state_in.particle_qd, count=owned)
        wp.copy(soft_in.particle_f, state_in.particle_f, count=owned)
        xpbd_springs.step_springs(soft, soft_in, soft_out, dt, particles, control)

        view = soft.model
        wp.launch(
            _harvest,
            bodies,
            inputs=[
                dt,
                state_out.body_qd,
                soft_out.body_qd,
                soft_out.body_q,
                view.body_mass,
                view.body_inertia,
                state_in.body_f,
            ],
            outputs=[self._feedback, self.coupling_wrenches, state_out.body_f],
            device=device,
        )
        wp.launch(
            _write_particles,
            model.particle_count,
            inputs=[
                owned,
                soft_out.particle_q,
                soft_out.particle_qd,
                state_in.particle_q,
                state_in.particle_qd,
                state_in.particle_f,
            ],
            outputs=[state_out.particle_q, state_out.particle_qd, state_out.particle_f],
            device=device,
        )

    def get_coupling_wrenches(self):
        """Return device-resident net momentum feedback [N, N m], one row per body."""
        return self.coupling_wrenches

    def notify_model_changed(self, flags):
        self.rigid_solver.notify_model_changed(flags)
        body = (
            newton.ModelFlags.BODY_PROPERTIES
            | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        )
        if flags & body:
            # After rigid refreshes its inverse weights; in place for graphs.
            self._refresh_proxy_bodies(self.deformable_solver.model)
        self.deformable_solver.notify_model_changed(flags)

    def update_contacts(self, contacts, state=None):
        # rigid owns every rigid pair and shape ID is global: its export fills
        # the runtime's rigid arrays (and force). Soft rows stay untouched.
        self.rigid_solver.update_contacts(contacts, state)
