# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Particle step of ``ProxyMomentumXPBD`` (the local XPBD numerics).

One Jacobi pass accumulates distance springs, signed dihedral bending (unit-
normal gradients), the distortional and volume tetrahedron terms, particle
self-contact and precomputed particle/shape soft contacts into shared
particle deltas.

Bodies without joints are admitted only with a zero-capacity rigid-contact
buffer: a transient lack of active rigid rows isn't a structural guarantee.

Soft contact rows come from the collision pipeline. Shape endpoints and
surface drift are in the body frame; normals, COM twists, and both output
buffers use world axes. The body buffer accumulates impulses, whereas the
particle buffer accumulates position corrections. Rows naming a particle
outside this model (a coupled view holds only a particle prefix), an inactive
particle or a shape without particle collision are skipped; the rows are
never copied.
"""

import warp as wp
from newton import BodyFlags, ParticleFlags, ShapeFlags


def supports_spring_step(solver, state_in, state_out, contacts):
    """Reject whole models that may require a rigid contact or joint solve."""
    m = solver.model
    free_particles = contacts is None and not (m.body_count or m.shape_count)
    soft_contact_model = (
        contacts is not None
        and m.shape_count > 0
        and (
            not m.body_count
            or (
                contacts.rigid_contact_max == 0
                and not solver.compute_body_velocity_from_position_delta
            )
        )
    )
    return (
        # the local XPBD does not project surface triangles; only explicit
        # edge constraints contribute bending deltas in this step. The mesh
        # remains available to collision generation and other consumers.
        (m.spring_count > 0 or m.tet_count > 0 or m.edge_count > 0)
        and m.particle_count > 0
        and not m.joint_count
        and (
            (m.particle_max_radius == 0.0 and m.particle_grid is None)
            or (m.particle_max_radius > 0.0 and m.particle_grid is not None)
        )
        and (free_particles or soft_contact_model)
        and not solver.enable_restitution
        and not solver._spring_deterministic
        and not wp.config.deterministic
        and not (state_in.requires_grad or state_out.requires_grad)
    )


# Warp 1.16 hashgrid.h: floor in signed world space, then shift, guard, and
# wrap. Retain the *physical* cell identity: a wrapped alias is a candidate,
# not a periodic image for the narrowphase. Newton uses an ungrouped query.
_CELL_MIN = wp.constant(-(1 << 20))


@wp.func
def _cell(pos: wp.vec3, inv_width: float):
    return wp.vec3i(
        int(wp.floor(pos[0] * inv_width)),
        int(wp.floor(pos[1] * inv_width)),
        int(wp.floor(pos[2] * inv_width)),
    )


@wp.func
def _cell_id(x: int, y: int, z: int, dims: wp.vec3i):
    cx = (wp.max(x, _CELL_MIN) - _CELL_MIN) % dims[0]
    cy = (wp.max(y, _CELL_MIN) - _CELL_MIN) % dims[1]
    cz = (wp.max(z, _CELL_MIN) - _CELL_MIN) % dims[2]
    return cx + dims[0] * (cy + dims[1] * cz)


@wp.func
def _bucket(cell: int, mask: int):
    # Mix the high bits too: consecutive z planes can be far apart in the
    # flattened grid. Secondary collisions only cost list traversal.
    key = wp.uint32(cell)
    key = (key ^ (key >> wp.uint32(16))) * wp.uint32(0x7FEB352D)
    key = (key ^ (key >> wp.uint32(15))) * wp.uint32(0x119DE1F3)
    return int((key ^ (key >> wp.uint32(16))) & wp.uint32(mask))


@wp.kernel(enable_backward=False)
def _insert_particles(
    predicted: wp.array[wp.vec3],
    width: float,
    dims: wp.vec3i,
    heads: wp.array[int],
    links: wp.array[int],
    cells: wp.array[int],
):
    i = wp.tid()
    coords = _cell(predicted[i], 1.0 / width)
    key = _cell_id(coords[0], coords[1], coords[2], dims)
    cells[i] = key
    links[i] = wp.atomic_exch(heads, _bucket(key, heads.shape[0] - 1), i)


@wp.kernel(enable_backward=False)
def _particle_contacts(
    dims: wp.vec3i,
    width: float,
    heads: wp.array[int],
    links: wp.array[int],
    cells: wp.array[int],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    radii: wp.array[float],
    flags: wp.array[int],
    max_radius: float,
    cohesion: float,
    friction: float,
    dt: float,
    relaxation: float,
    delta: wp.array[wp.vec3],
):
    i = wp.tid()
    if (flags[i] & ParticleFlags.ACTIVE) == 0:
        return
    correction = wp.vec3()
    x, v, wi = q[i], qd[i], inv_mass[i]
    radius = wp.vec3(radii[i] + max_radius + cohesion)
    inv = 1.0 / width
    lo = _cell(x - radius, inv)
    hi = _cell(x + radius, inv)
    # At most one pass per wrapped dimension. Below the negative native guard
    # all clamped virtual cells designate the same bucket: visit it only once.
    for axis in range(3):
        hi[axis] = wp.max(_CELL_MIN, wp.min(hi[axis], lo[axis] + dims[axis] - 1))
        lo[axis] = wp.max(_CELL_MIN, lo[axis])
    for z in range(lo[2], hi[2] + 1):
        for y in range(lo[1], hi[1] + 1):
            for cx in range(lo[0], hi[0] + 1):
                key = _cell_id(cx, y, z, dims)
                j = heads[_bucket(key, heads.shape[0] - 1)]
                while j >= 0:
                    if cells[j] == key and j != i and (flags[j] & ParticleFlags.ACTIVE):
                        wj = inv_mass[j]
                        proxy_ok = (flags[i] & ParticleFlags.PROXY) == 0 or (
                            (flags[j] & ParticleFlags.PROXY) == 0 and wj > 0.0
                        )
                        separation = x - q[j]
                        distance = wp.length(separation)
                        gap = distance - radii[i] - radii[j]
                        if (
                            proxy_ok
                            and gap <= cohesion
                            and distance > 0.0
                            and wi + wj > 0.0
                        ):
                            n = separation / distance
                            relative = v - qd[j]
                            slide = relative - n * wp.dot(n, relative)
                            slip = wp.max(friction * gap, -wp.length(slide) * dt)
                            correction += (wp.normalize(slide) * slip - n * gap) / (
                                wi + wj
                            )
                    j = links[j]
    wp.atomic_add(delta, i, correction * wi * relaxation)


def project_particle_contacts(
    model, grid, width, positions, velocities, delta, dt, relaxation
):
    """Add one particle-contact pass using the grid of predicted positions."""
    wp.launch(
        _particle_contacts,
        model.particle_count,
        inputs=[
            grid[0],
            width,
            *grid[1:],
            positions,
            velocities,
            model.particle_inv_mass,
            model.particle_radius,
            model.particle_flags,
            model.particle_max_radius,
            model.particle_cohesion,
            model.particle_mu,
            dt,
            relaxation,
        ],
        outputs=[delta],
        device=model.device,
    )


@wp.kernel(enable_backward=False)
def _project(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    endpoints: wp.array[int],
    rest: wp.array[float],
    stiffness: wp.array[float],
    damping: wp.array[float],
    dt: float,
    delta: wp.array[wp.vec3],
):
    row = wp.tid()
    a, b = endpoints[2 * row], endpoints[2 * row + 1]
    wa, wb = inv_mass[a], inv_mass[b]
    ab = q[a] - q[b]
    length = wp.length(ab)
    ke, kd = stiffness[row], damping[row]
    if length == 0.0 or wa + wb <= 0.0 or ke <= 0.0 or kd < 0.0:
        return
    direction = ab / length
    compliance = 1.0 / (ke * dt * dt)
    drag = kd / (ke * dt)
    relative_travel = dt * wp.dot(direction, qd[a] - qd[b])
    # The reference clears every spring multiplier before EACH projection
    # pass. Its alpha*lambda term is zero, so the new multiplier is just dl.
    dl = -(length - rest[row] + drag * relative_travel) / (
        (1.0 + drag) * (wa + wb) + compliance
    )
    wp.atomic_add(delta, a, (wa * dl) * direction)
    wp.atomic_add(delta, b, (wb * dl) * (-direction))


def project_springs(model, positions, velocities, delta, dt):
    """Accumulate one Jacobi pass into delta; never clear other constraints' deltas."""
    wp.launch(
        _project,
        model.spring_count,
        inputs=[
            positions,
            velocities,
            model.particle_inv_mass,
            model.spring_indices,
            model.spring_rest_length,
            model.spring_stiffness,
            model.spring_damping,
            dt,
        ],
        outputs=[delta],
        device=model.device,
    )


@wp.kernel(enable_backward=False)
def _project_dihedrals(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    indices: wp.array2d[int],
    rest: wp.array[float],
    material: wp.array2d[float],
    dt: float,
    delta: wp.array[wp.vec3],
):
    row = wp.tid()
    a, b, c, d = indices[row, 0], indices[row, 1], indices[row, 2], indices[row, 3]
    ke, kd = material[row, 0], material[row, 1]
    if a < 0 or b < 0 or c < 0 or d < 0 or ke <= 0.0 or kd < 0.0:
        return

    # a and b are the two opposite vertices. c -> d orients the shared edge.
    ac, ad = q[c] - q[a], q[d] - q[a]
    bc, bd = q[c] - q[b], q[d] - q[b]
    edge = q[d] - q[c]
    face_a, face_b = wp.cross(ac, ad), wp.cross(bd, bc)
    area_a, area_b, length = wp.length(face_a), wp.length(face_b), wp.length(edge)
    if area_a < 1.0e-6 or area_b < 1.0e-6 or length < 1.0e-6:
        return
    na, nb, tangent = face_a / area_a, face_b / area_b, edge / length
    angle = wp.atan2(wp.dot(wp.cross(na, nb), tangent), wp.dot(na, nb))
    ga, gb = -na * length, -nb * length
    gc = na * wp.dot(ad, tangent) + nb * wp.dot(bd, tangent)
    gd = -na * wp.dot(ac, tangent) - nb * wp.dot(bc, tangent)
    wa, wb, wc, wd = inverse_mass[a], inverse_mass[b], inverse_mass[c], inverse_mass[d]
    weight = (
        wa * wp.length_sq(ga)
        + wb * wp.length_sq(gb)
        + wc * wp.length_sq(gc)
        + wd * wp.length_sq(gd)
    )
    if weight <= 0.0:
        return
    compliance = 1.0 / (ke * dt * dt)
    drag = kd / (ke * dt)
    travel = dt * (
        wp.dot(ga, qd[a]) + wp.dot(gb, qd[b]) + wp.dot(gc, qd[c]) + wp.dot(gd, qd[d])
    )
    # Each Jacobi pass starts with zero edge multipliers in the pinned solver.
    impulse = -(angle - rest[row] + drag * travel) / (
        (1.0 + drag) * weight + compliance
    )
    wp.atomic_add(delta, a, wa * impulse * ga)
    wp.atomic_add(delta, b, wb * impulse * gb)
    wp.atomic_add(delta, c, wc * impulse * gc)
    wp.atomic_add(delta, d, wd * impulse * gd)


def project_bending(model, positions, velocities, delta, dt):
    """Accumulate one bending pass into the shared Jacobi particle deltas."""
    wp.launch(
        _project_dihedrals,
        dim=model.edge_count,
        inputs=[
            positions,
            velocities,
            model.particle_inv_mass,
            model.edge_indices,
            model.edge_rest_angle,
            model.edge_bending_properties,
            dt,
        ],
        outputs=[delta],
        device=model.device,
    )


@wp.kernel(enable_backward=False)
def _project_tets(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    invmass: wp.array[float],
    indices: wp.array2d[int],
    rest_inverse: wp.array[wp.mat33],
    materials: wp.array2d[float],
    activation: wp.array[float],
    dt: float,
    relaxation: float,
    delta: wp.array[wp.vec3],
):
    t = wp.tid()
    a, b, c, d = indices[t, 0], indices[t, 1], indices[t, 2], indices[t, 3]
    mu, bulk, damping = materials[t, 0], materials[t, 1], materials[t, 2]
    rest = rest_inverse[t]
    inverse_volume = 6.0 * wp.determinant(rest)
    if inverse_volume <= 0.0 or mu <= 0.0 or bulk <= 0.0:
        return

    f = wp.matrix_from_cols(q[b] - q[a], q[c] - q[a], q[d] - q[a]) * rest
    f0, f1, f2 = wp.transpose(f)[0], wp.transpose(f)[1], wp.transpose(f)[2]
    for term in range(2):
        stiffness = mu
        violation = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2) - 3.0
        derivative = f * 2.0
        if term == 1:
            stiffness = bulk
            violation = wp.determinant(f) - 1.0 + activation[t]
            derivative = wp.matrix_from_cols(
                wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
            )
        if violation != 0.0:
            gradients = wp.transpose(derivative * wp.transpose(rest))
            gb, gc, gd = gradients[0], gradients[1], gradients[2]
            ga = -gb - gc - gd
            w = (
                wp.dot(ga, ga) * invmass[a]
                + wp.dot(gb, gb) * invmass[b]
                + wp.dot(gc, gc) * invmass[c]
                + wp.dot(gd, gd) * invmass[d]
            )
            if w > 0.0:
                alpha = inverse_volume / stiffness / dt / dt
                gamma, travel = float(0.0), float(0.0)
                if damping > 0.0:
                    gamma = damping / (stiffness * dt)
                    travel = dt * (
                        wp.dot(ga, qd[a])
                        + wp.dot(gb, qd[b])
                        + wp.dot(gc, qd[c])
                        + wp.dot(gd, qd[d])
                    )
                multiplier = -(violation + gamma * travel) / ((1.0 + gamma) * w + alpha)
                wp.atomic_add(delta, a, invmass[a] * multiplier * ga * relaxation)
                wp.atomic_add(delta, b, invmass[b] * multiplier * gb * relaxation)
                wp.atomic_add(delta, c, invmass[c] * multiplier * gc * relaxation)
                wp.atomic_add(delta, d, invmass[d] * multiplier * gd * relaxation)


def project_tetrahedra(model, positions, velocities, control, delta, dt, relaxation):
    """Accumulate both elastic terms into the current iteration's particle deltas."""
    activation = model.tet_activations if control is None else control.tet_activations
    wp.launch(
        _project_tets,
        model.tet_count,
        inputs=[
            positions,
            velocities,
            model.particle_inv_mass,
            model.tet_indices,
            model.tet_poses,
            model.tet_materials,
            activation,
            dt,
            relaxation,
        ],
        outputs=[delta],
        device=model.device,
    )


@wp.kernel(enable_backward=False)
def _project_soft(
    count: wp.array[int],
    particles: wp.array[int],
    shapes: wp.array[int],
    local_point: wp.array[wp.vec3],
    local_drift: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_flags: wp.array[wp.int32],
    shape_mu: wp.array[float],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    radius: wp.array[float],
    flags: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_m: wp.array[float],
    body_inv_i: wp.array[wp.mat33],
    body_flags: wp.array[int],
    mu: float,
    adhesion: float,
    dt: float,
    relaxation: float,
    delta: wp.array[wp.vec3],
    impulse: wp.array[wp.spatial_vector],
):
    row = wp.tid()
    # Launch size is the soft capacity, not a host read of the active count.
    if row >= count[0]:
        return
    p, s = particles[row], shapes[row]
    if p < 0 or p >= flags.shape[0] or (flags[p] & ParticleFlags.ACTIVE) == 0:
        return
    if (shape_flags[s] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    b = shape_body[s]
    if flags[p] & ParticleFlags.PROXY:
        if b < 0:
            return
        if (body_flags[b] & BodyFlags.PROXY) or body_inv_m[b] == 0.0:
            return

    point = local_point[row]
    velocity = local_drift[row]
    arm = wp.vec3()
    n = normal[row]
    inverse_weight = inv_mass[p]
    if b >= 0:
        pose = body_q[b]
        point = wp.transform_point(pose, point)
        arm = point - wp.transform_point(pose, body_com[b])
        twist = body_qd[b]
        velocity = (
            wp.spatial_top(twist)
            + wp.cross(wp.spatial_bottom(twist), arm)
            + wp.transform_vector(pose, velocity)
        )
        lever_local = wp.quat_rotate_inv(
            wp.transform_get_rotation(pose), wp.cross(arm, n)
        )
        inverse_weight += body_inv_m[b] + wp.dot(
            lever_local, body_inv_i[b] * lever_local
        )

    gap = wp.dot(n, q[p] - point) - radius[p]
    if gap > adhesion or inverse_weight == 0.0:
        return
    rel = qd[p] - velocity
    tangent = rel - wp.dot(n, rel) * n
    friction = (shape_mu[s] + mu) * 0.5
    slip = wp.max(friction * gap, -dt * wp.length(tangent))
    push = ((wp.normalize(tangent) * slip - n * gap) / inverse_weight) * relaxation
    wp.atomic_add(delta, p, inv_mass[p] * push)
    if b >= 0:
        contact_impulse = push / dt
        wp.atomic_sub(
            impulse,
            b,
            wp.spatial_vector(contact_impulse, wp.cross(arm, contact_impulse)),
        )


def project_soft_contacts(
    solver,
    contacts,
    particle_q,
    particle_qd,
    body_q,
    body_qd,
    particle_delta,
    body_delta,
    dt,
):
    """Accumulate one Jacobi pass, using fresh body poses and effective inertia."""
    m = solver.model
    wp.launch(
        _project_soft,
        dim=contacts.soft_contact_max,
        inputs=[
            contacts.soft_contact_count,
            contacts.soft_contact_particle,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            m.shape_body,
            m.shape_flags,
            m.shape_material_mu,
            particle_q,
            particle_qd,
            m.particle_inv_mass,
            m.particle_radius,
            m.particle_flags,
            body_q,
            body_qd,
            m.body_com,
            solver.body_inv_mass_effective,
            solver.body_inv_inertia_effective,
            m.body_flags,
            m.soft_contact_mu,
            m.particle_adhesion,
            dt,
            solver.soft_contact_relaxation,
        ],
        outputs=[particle_delta, body_delta],
        device=m.device,
    )


@wp.kernel(enable_backward=False)
def _correct(
    initial: wp.array[wp.vec3],
    predicted: wp.array[wp.vec3],
    flags: wp.array[int],
    delta: wp.array[wp.vec3],
    dt: float,
    vmax: float,
    position: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
):
    i = wp.tid()
    if flags[i] & ParticleFlags.ACTIVE:
        x = predicted[i] + delta[i]
        v = (x - initial[i]) / dt
        speed = wp.length(v)
        if speed > vmax:
            v *= vmax / speed
            x = initial[i] + v * dt
        position[i] = x
        velocity[i] = v


def step_springs(solver, state_in, state_out, dt, contacts=None, control=None):
    """Advance an admitted model, preserving Newton's writable state ping-pong."""
    model = solver.model
    if contacts is not None:
        contacts._assert_particle_only_soft_contacts("ProxyMomentumXPBD")
    body_q = body_qd = body_delta = None
    solver._body_delta_counter = 0
    if solver._spring_workspace is None:
        solver._spring_workspace = (
            wp.empty_like(state_in.particle_q),
            wp.empty_like(state_out.particle_qd),
        )
    initial, delta = solver._spring_workspace
    solver.particle_q_init = initial
    wp.copy(initial, state_in.particle_q)
    solver.integrate_particles(model, state_in, state_out, dt)
    current, other = state_out, state_in
    self_contact = model.particle_count > 1 and model.particle_grid is not None
    if self_contact:
        # Build once after prediction, not after every Jacobi correction. Grid
        # membership stays fixed for this step; distances use the current pose.
        width = 2.0 * model.particle_max_radius + model.particle_cohesion
        if width <= 0.0:
            raise ValueError("Particle grid cell width must be positive")
        grid = getattr(solver, "_spring_contact_grid", None)
        if grid is None:
            # Warp 1.16 exposes HashGrid dimensions only as constructor fields.
            # No native grid descriptor (or transient host pointer) is captured.
            ref = model.particle_grid
            dims = wp.vec3i(ref._dim_x, ref._dim_y, ref._dim_z)
            n = model.particle_count
            grid = solver._spring_contact_grid = (
                dims,
                wp.empty(1 << (n - 1).bit_length(), dtype=int, device=model.device),
                wp.empty(n, dtype=int, device=model.device),
                wp.empty(n, dtype=int, device=model.device),
            )
        dims, heads, links, cells = grid
        heads.fill_(-1)
        wp.launch(
            _insert_particles,
            model.particle_count,
            inputs=[current.particle_q, width, dims],
            outputs=[heads, links, cells],
            device=model.device,
        )
    if model.body_count:
        body_q, body_qd = state_out.body_q, state_out.body_qd
        body_delta = getattr(solver, "_spring_body_delta", None)
        if body_delta is None:
            body_delta = solver._spring_body_delta = wp.empty_like(body_qd)
        solver.integrate_bodies(model, state_in, state_out, dt, solver.angular_damping)
    for _ in range(solver.iterations):
        delta.zero_()
        if body_delta is not None:
            body_delta.zero_()
        if contacts is not None and contacts.soft_contact_max:
            project_soft_contacts(
                solver,
                contacts,
                current.particle_q,
                current.particle_qd,
                body_q,
                body_qd,
                delta,
                body_delta,
                dt,
            )
        if self_contact:
            project_particle_contacts(
                model,
                grid,
                width,
                current.particle_q,
                current.particle_qd,
                delta,
                dt,
                solver.soft_contact_relaxation,
            )
        if model.spring_count:
            project_springs(model, current.particle_q, current.particle_qd, delta, dt)
        if model.edge_count:
            project_bending(model, current.particle_q, current.particle_qd, delta, dt)
        if model.tet_count:
            project_tetrahedra(
                model,
                current.particle_q,
                current.particle_qd,
                control,
                delta,
                dt,
                solver.soft_body_relaxation,
            )
        wp.launch(
            _correct,
            model.particle_count,
            inputs=[
                initial,
                current.particle_q,
                model.particle_flags,
                delta,
                dt,
                model.particle_max_velocity,
            ],
            outputs=[other.particle_q, other.particle_qd],
            device=model.device,
        )
        current, other = other, current
        if body_delta is not None:
            # No rigid contact rows are possible in this profile. Their counts
            # would all be zero, i.e. unit weight for the soft contact impulse.
            body_q, body_qd = solver._apply_body_deltas(
                model, state_in, state_out, body_delta, dt
            )
    if body_q is not None and body_q.ptr != state_out.body_q.ptr:
        wp.copy(state_out.body_q, body_q)
        wp.copy(state_out.body_qd, body_qd)
    if model.body_count:
        # Preserve the upstream prescribed-state contract even when body flags
        # have changed since the last effective-inertia refresh.
        solver.copy_kinematic_body_state(model, state_in, state_out)
    if state_out.body_parent_f is not None:
        state_out.body_parent_f.zero_()  # no joints in the admitted profile
    if current.particle_q.ptr != state_out.particle_q.ptr:
        wp.copy(state_out.particle_q, current.particle_q)
        wp.copy(state_out.particle_qd, current.particle_qd)
    solver._particle_delta_counter = solver.iterations % 2
    # update_contacts() exposes only rigid impulses. An explicitly requested
    # rigid force buffer must be valid (and all zero), not marked unavailable.
    capacity = contacts.rigid_contact_max if contacts is not None else 0
    if contacts is not None and contacts.force is not None:
        buffer = getattr(solver, "_spring_zero_rigid_impulse", None)
        if buffer is None or buffer.shape != (capacity,):
            buffer = solver._spring_zero_rigid_impulse = wp.zeros(
                capacity, dtype=wp.spatial_vector, device=model.device
            )
        solver._contact_impulse = buffer
    else:
        solver._contact_impulse = None
    solver._contact_impulse_capacity = capacity
    solver._last_dt = dt
