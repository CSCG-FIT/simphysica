# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Build rigid equality, friction, limit and contact rows for the rigid solver.

Connect, weld and joint equality, dry friction, limit and contact rows use local
impedance conversion, appended in the rigid solver order to shared counters. The
joint-space rows (polynomial joint equalities, dry DoF friction and joint
limits) are built here; body equalities and contacts in their own modules.
"""

from functools import lru_cache

import warp as wp

from . import rigid_types as types
from .body_equality_rows import append_body_equalities
from .rigid_contact_rows import append_contacts
from .rigid_transmission import _rotation_vector
from .rigid_types import vec5, vec12
from .row_impedance import write_row


@wp.kernel(enable_backward=False)
def _zero_counts(
    ne: wp.array[int],
    nf: wp.array[int],
    nl: wp.array[int],
    nefc: wp.array[int],
    nblocks: wp.array[int],
    used: wp.array[int],
):
    world = wp.tid()
    ne[world] = 0
    nf[world] = 0
    nl[world] = 0
    nefc[world] = 0
    nblocks[world] = 0
    used[world] = 0


@lru_cache(maxsize=None)
def _joint_equality(sparse, newton):
    @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
    def kernel(
        nv: int,
        timestep: wp.array[float],
        flags: int,
        rest: wp.array2d[float],
        coords: wp.array[int],
        dofs: wp.array[int],
        invweight: wp.array2d[float],
        first: wp.array[int],
        second: wp.array[int],
        solref: wp.array2d[wp.vec2],
        solimp: wp.array2d[vec5],
        coeff: wp.array2d[vec12],
        equalities: wp.array[int],
        qpos: wp.array2d[float],
        qvel: wp.array2d[float],
        active: wp.array2d[bool],
        maxrows: int,
        maxnnz: int,
        ne: wp.array[int],
        nrows: wp.array[int],
        category: wp.array2d[int],
        owner: wp.array2d[int],
        block_start: wp.array2d[int],
        block_size: wp.array2d[int],
        nblocks: wp.array[int],
        nnz: wp.array2d[int],
        row_start: wp.array2d[int],
        columns: wp.array3d[int],
        jacobian: wp.array3d[float],
        position: wp.array2d[float],
        margin: wp.array2d[float],
        diag: wp.array2d[float],
        velocity: wp.array2d[float],
        reference: wp.array2d[float],
        friction: wp.array2d[float],
        used: wp.array[int],
    ):
        world, index = wp.tid()
        eq = equalities[index]
        if not active[world, eq]:
            return
        wp.atomic_add(ne, world, 1)
        row = wp.atomic_add(nrows, world, 1)
        if row >= maxrows:
            return
        if wp.static(sparse and newton):
            block = wp.atomic_add(nblocks, world, 1)
            block_start[world, block] = row
            block_size[world, block] = 1

        j1, j2 = first[eq], second[eq]
        if wp.static(sparse):
            width = wp.where(j2 >= 0, 2, 1)
            address = wp.atomic_add(used, world, width)
            if address + width > maxnnz:
                # Drop storage for this attempted row, including stale replay metadata.
                nnz[world, row] = 0
                row_start[world, row] = 0
                return
            nnz[world, row] = width
            row_start[world, row] = address
        else:
            for column in range(nv):
                jacobian[world, row, column] = 0.0

        q1, v1 = coords[j1], dofs[j1]
        rw, mw = world % rest.shape[0], world % invweight.shape[0]
        poly = coeff[world % coeff.shape[0], eq]
        target = poly[0]
        speed = qvel[world, v1]
        weight = invweight[mw, v1]
        if wp.static(sparse):
            columns[world, 0, address] = v1
            jacobian[world, 0, address] = 1.0
        else:
            jacobian[world, row, v1] = 1.0
        if j2 >= 0:
            q2, v2 = coords[j2], dofs[j2]
            x = qpos[world, q2] - rest[rw, q2]
            target = poly[0] + x * (
                poly[1] + x * (poly[2] + x * (poly[3] + x * poly[4]))
            )
            slope = poly[1] + x * (
                2.0 * poly[2] + x * (3.0 * poly[3] + x * 4.0 * poly[4])
            )
            speed -= slope * qvel[world, v2]
            weight += invweight[mw, v2]
            if wp.static(sparse):
                columns[world, 0, address + 1] = v2
                jacobian[world, 0, address + 1] = -slope
            else:
                jacobian[world, row, v2] = -slope
        error = qpos[world, q1] - rest[rw, q1] - target
        write_row(
            flags,
            world,
            timestep[world % timestep.shape[0]],
            row,
            error,
            error,
            weight,
            solref[world % solref.shape[0], eq],
            solimp[world % solimp.shape[0], eq],
            0.0,
            speed,
            types.ConstraintType.EQUALITY,
            eq,
            category,
            owner,
            position,
            margin,
            diag,
            velocity,
            reference,
            friction,
        )

    return kernel


@lru_cache(maxsize=None)
def _friction_dof(sparse, newton):
    @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
    def kernel(
        nv: int,
        timesteps: wp.array[float],
        flags: int,
        refs: wp.array2d[wp.vec2],
        profiles: wp.array2d[vec5],
        limits: wp.array2d[float],
        weights: wp.array2d[float],
        qvel: wp.array2d[float],
        maxrows: int,
        maxnnz: int,
        nf: wp.array[int],
        nrows: wp.array[int],
        kinds: wp.array2d[int],
        owners: wp.array2d[int],
        block_start: wp.array2d[int],
        block_size: wp.array2d[int],
        nblocks: wp.array[int],
        nnz: wp.array2d[int],
        row_start: wp.array2d[int],
        columns: wp.array3d[int],
        jacobian: wp.array3d[float],
        positions: wp.array2d[float],
        margins: wp.array2d[float],
        diagonals: wp.array2d[float],
        velocities: wp.array2d[float],
        accelerations: wp.array2d[float],
        losses: wp.array2d[float],
        used: wp.array[int],
    ):
        world, dof = wp.tid()
        bound = limits[world % limits.shape[0], dof]
        if bound <= 0.0:
            return
        wp.atomic_add(nf, world, 1)
        row = wp.atomic_add(nrows, world, 1)
        if row >= maxrows:
            return
        if wp.static(sparse and newton):
            block = wp.atomic_add(nblocks, world, 1)
            block_start[world, block] = row
            block_size[world, block] = 1
        if wp.static(sparse):
            slot = wp.atomic_add(used, world, 1)
            if slot >= maxnnz:
                # Counts include attempts; a dropped row must not address an old slot.
                nnz[world, row] = 0
                row_start[world, row] = 0
                return
            nnz[world, row] = 1
            row_start[world, row] = slot
            columns[world, 0, slot] = dof
            jacobian[world, 0, slot] = 1.0
        else:
            for col in range(nv):
                jacobian[world, row, col] = float(col == dof)

        # Dry friction has no positional error or spring component. The force
        # bound limits the eventual constraint force, not its velocity target.
        write_row(
            flags,
            world,
            timesteps[world % timesteps.shape[0]],
            row,
            0.0,
            0.0,
            weights[world % weights.shape[0], dof],
            refs[world % refs.shape[0], dof],
            profiles[world % profiles.shape[0], dof],
            0.0,
            qvel[world, dof],
            types.ConstraintType.FRICTION_DOF,
            dof,
            kinds,
            owners,
            positions,
            margins,
            diagonals,
            velocities,
            accelerations,
            losses,
            bound,
        )

    return kernel


@lru_cache(maxsize=None)
def _joint_limit(ball, sparse, newton):
    @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
    def kernel(
        nv: int,
        timestep: wp.array[float],
        flags: int,
        qadr: wp.array[int],
        vadr: wp.array[int],
        solref: wp.array2d[wp.vec2],
        solimp: wp.array2d[vec5],
        bounds: wp.array2d[wp.vec2],
        margin: wp.array2d[float],
        invweight: wp.array2d[float],
        joints: wp.array[int],
        qpos: wp.array2d[float],
        qvel: wp.array2d[float],
        maxrows: int,
        maxnnz: int,
        nlimit: wp.array[int],
        nrows: wp.array[int],
        category: wp.array2d[int],
        owner: wp.array2d[int],
        block_start: wp.array2d[int],
        block_size: wp.array2d[int],
        nblocks: wp.array[int],
        nnz: wp.array2d[int],
        row_start: wp.array2d[int],
        columns: wp.array3d[int],
        jacobian: wp.array3d[float],
        position: wp.array2d[float],
        row_margin: wp.array2d[float],
        diag: wp.array2d[float],
        velocity: wp.array2d[float],
        reference: wp.array2d[float],
        friction: wp.array2d[float],
        used: wp.array[int],
    ):
        world, index = wp.tid()
        joint = joints[index]
        q = qadr[joint]
        dof = vadr[joint]
        limits = bounds[world % bounds.shape[0], joint]
        activation_margin = margin[world % margin.shape[0], joint]
        axis = wp.vec3()
        if wp.static(ball):
            quaternion = wp.quat(
                qpos[world, q],
                qpos[world, q + 1],
                qpos[world, q + 2],
                qpos[world, q + 3],
            )
            vector = _rotation_vector(wp.normalize(quaternion))
            angle = wp.length(vector)
            direction = wp.where(angle == 0.0, vector, vector / angle)
            axis = -direction
            distance = wp.max(limits[0], limits[1]) - angle
        else:
            lower = qpos[world, q] - limits[0]
            upper = limits[1] - qpos[world, q]
            distance = wp.min(lower, upper)
            axis[0] = wp.where(lower < upper, 1.0, -1.0)

        gap = distance - activation_margin
        if not (gap < 0.0):
            return
        # Attempted counts are reported even when the configured row budget is exhausted.
        wp.atomic_add(nlimit, world, 1)
        row = wp.atomic_add(nrows, world, 1)
        if row >= maxrows:
            return
        if wp.static(sparse and newton):
            block = wp.atomic_add(nblocks, world, 1)
            block_start[world, block] = row
            block_size[world, block] = 1

        width = wp.static(3 if ball else 1)
        if wp.static(sparse):
            nnz[world, row] = width
            address = wp.atomic_add(used, world, width)
            if address + width > maxnnz:
                return
            row_start[world, row] = address
        else:
            for column in range(nv):
                jacobian[world, row, column] = 0.0

        speed = float(0.0)
        for k in range(width):
            if wp.static(sparse):
                columns[world, 0, address + k] = dof + k
                jacobian[world, 0, address + k] = axis[k]
            else:
                jacobian[world, row, dof + k] = axis[k]
            speed += axis[k] * qvel[world, dof + k]
        write_row(
            flags,
            world,
            timestep[world % timestep.shape[0]],
            row,
            gap,
            gap,
            invweight[world % invweight.shape[0], dof],
            solref[world % solref.shape[0], joint],
            solimp[world % solimp.shape[0], joint],
            activation_margin,
            speed,
            types.ConstraintType.LIMIT_JOINT,
            joint,
            category,
            owner,
            position,
            row_margin,
            diag,
            velocity,
            reference,
            friction,
        )

    return kernel


def make_constraint(m, d):
    """Publish equality, friction, joint limit and contact rows using shared counters."""
    efc = d.efc
    device = d.nefc.device
    used = wp.empty(d.nworld, dtype=int, device=device)
    wp.launch(
        _zero_counts,
        d.nworld,
        inputs=[d.ne, d.nf, d.nl, d.nefc, efc.jtdaj_nblock, used],
        device=device,
    )
    flags = m.opt.disableflags
    if flags & types.DisableBit.CONSTRAINT:
        return
    newton = m.opt.solver == types.SolverType.NEWTON
    outputs = [
        d.nefc,
        efc.type,
        efc.id,
        efc.jtdaj_adr,
        efc.jtdaj_nrow,
        efc.jtdaj_nblock,
        efc.J_rownnz,
        efc.J_rowadr,
        efc.J_colind,
        efc.J,
        efc.pos,
        efc.margin,
        efc.D,
        efc.vel,
        efc.aref,
        efc.frictionloss,
        used,
    ]
    prefix = [m.nv, m.opt.timestep, flags]
    if m.neq and not flags & types.DisableBit.EQUALITY:
        append_body_equalities(m, d, prefix, outputs)
    if m.eq_jnt_adr.size and not flags & types.DisableBit.EQUALITY:
        wp.launch(
            _joint_equality(m.is_sparse, newton),
            (d.nworld, m.eq_jnt_adr.size),
            inputs=[
                *prefix,
                m.qpos0,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.dof_invweight0,
                m.eq_obj1id,
                m.eq_obj2id,
                m.eq_solref,
                m.eq_solimp,
                m.eq_data,
                m.eq_jnt_adr,
                d.qpos,
                d.qvel,
                d.eq_active,
                d.njmax,
                d.njmax_nnz,
            ],
            outputs=[d.ne, *outputs],
            device=device,
        )
    if not flags & types.DisableBit.FRICTIONLOSS:
        wp.launch(
            _friction_dof(m.is_sparse, newton),
            (d.nworld, m.nv),
            inputs=[
                *prefix,
                m.dof_solref,
                m.dof_solimp,
                m.dof_frictionloss,
                m.dof_invweight0,
                d.qvel,
                d.njmax,
                d.njmax_nnz,
            ],
            outputs=[d.nf, *outputs],
            device=device,
        )
    for ball, joints in (
        (True, m.jnt_limited_ball_adr),
        (False, m.jnt_limited_slide_hinge_adr),
    ):
        if joints.size and not flags & types.DisableBit.LIMIT:
            wp.launch(
                _joint_limit(ball, m.is_sparse, newton),
                (d.nworld, joints.size),
                inputs=[
                    *prefix,
                    m.jnt_qposadr,
                    m.jnt_dofadr,
                    m.jnt_solref,
                    m.jnt_solimp,
                    m.jnt_range,
                    m.jnt_margin,
                    m.dof_invweight0,
                    joints,
                    d.qpos,
                    d.qvel,
                    d.njmax,
                    d.njmax_nnz,
                ],
                outputs=[d.nl, *outputs],
                device=device,
            )
    if d.naconmax and not flags & types.DisableBit.CONTACT:
        append_contacts(m, d, used, newton)
