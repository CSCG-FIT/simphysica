# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Body connect and weld equalities in the rigid solver EFC layout.

A connect equality appends three rows (world-frame anchor separation); a weld
appends six, three translational and three for the vector part of the relative
orientation quaternion scaled by the torque scale. Each block is contiguous and
ordered as rigid, so ``rigid_welds.RigidWeldForces`` reads reactions from
``efc.force`` unchanged. ``aref`` includes the ``Jdot qvel`` shift of the
pinned reference. Site-attached equalities are not covered (no production model
has sites). See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

from functools import lru_cache

import warp as wp

from . import rigid_types as types
from .rigid_types import vec5, vec12
from .row_impedance import write_row


@wp.func
def _mul_quat(u: wp.quat, v: wp.quat):
    # Scalar-first Hamilton product, the storage convention of xquat.
    return wp.quat(
        u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
        u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
        u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
        u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
    )


@wp.func
def _mul_axis(q: wp.quat, axis: wp.vec3):
    # q * (0, axis) without forming the pure quaternion.
    return wp.quat(
        -q[1] * axis[0] - q[2] * axis[1] - q[3] * axis[2],
        q[0] * axis[0] + q[2] * axis[2] - q[3] * axis[1],
        q[0] * axis[1] + q[3] * axis[0] - q[1] * axis[2],
        q[0] * axis[2] + q[1] * axis[1] - q[2] * axis[0],
    )


@wp.func
def _conjugate(q: wp.quat):
    return wp.quat(q[0], -q[1], -q[2], -q[3])


@wp.func
def _pure(v: wp.vec3):
    return wp.quat(0.0, v[0], v[1], v[2])


@wp.func
def _point_jacobian(
    root: wp.array[int],
    jnt_type: wp.array[int],
    jnt_dof: wp.array[int],
    dof_body: wp.array[int],
    dof_jnt: wp.array[int],
    ancestry: wp.array2d[int],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    cvel: wp.array2d[wp.spatial_vector],
    cdof_dot: wp.array2d[wp.spatial_vector],
    point: wp.vec3,
    body: int,
    dof: int,
    world: int,
):
    """Linear/angular Jacobian column of a body point and its time derivative."""
    if ancestry[body, dof] == 0:
        return wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    # Motion axes are about the root subtree COM, in world axes.
    offset = point - subtree_com[world, root[body]]
    axis = cdof[world, dof]
    angular = wp.spatial_top(axis)
    linear = wp.spatial_bottom(axis) + wp.cross(angular, offset)

    motion = cvel[world, body]
    point_velocity = wp.spatial_bottom(motion) - wp.cross(
        offset, wp.spatial_top(motion)
    )
    rate = cdof_dot[world, dof]
    joint = dof_jnt[dof]
    kind = jnt_type[joint]
    if kind == types.JointType.BALL or (
        kind == types.JointType.FREE and dof >= jnt_dof[joint] + 3
    ):
        # Quaternion DoFs rotate with their own body: cdof_dot = cvel x cdof.
        spin = cvel[world, dof_body[dof]]
        w = wp.spatial_top(spin)
        u = wp.spatial_bottom(spin)
        a = wp.spatial_top(axis)
        b = wp.spatial_bottom(axis)
        rate = wp.spatial_vector(wp.cross(w, a), wp.cross(w, b) + wp.cross(u, a))
    rate_angular = wp.spatial_top(rate)
    rate_linear = (
        wp.spatial_bottom(rate)
        + wp.cross(rate_angular, offset)
        + wp.cross(angular, point_velocity)
    )
    return linear, angular, rate_linear, rate_angular


@wp.func
def _equality_row(
    flags: int,
    world: int,
    dt: float,
    row: int,
    residual: float,
    gap: float,
    weight: float,
    ref: wp.vec2,
    profile: vec5,
    speed: float,
    shift: float,
    eq: int,
    kinds: wp.array2d[int],
    owners: wp.array2d[int],
    positions: wp.array2d[float],
    margins: wp.array2d[float],
    diagonals: wp.array2d[float],
    velocities: wp.array2d[float],
    accelerations: wp.array2d[float],
    losses: wp.array2d[float],
):
    write_row(
        flags,
        world,
        dt,
        row,
        residual,
        gap,
        weight,
        ref,
        profile,
        0.0,
        speed,
        types.ConstraintType.EQUALITY,
        eq,
        kinds,
        owners,
        positions,
        margins,
        diagonals,
        velocities,
        accelerations,
        losses,
    )
    # The reference acceleration also removes the velocity-product term Jdot qvel.
    accelerations[world, row] = accelerations[world, row] - shift


@lru_cache(maxsize=None)
def _body_equality(weld, sparse, newton):
    nrow = 6 if weld else 3

    @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
    def kernel(
        nv: int,
        timestep: wp.array[float],
        flags: int,
        root: wp.array[int],
        welded: wp.array[int],
        body_ndof: wp.array[int],
        body_dof: wp.array[int],
        body_invweight: wp.array2d[wp.vec2],
        jnt_type: wp.array[int],
        jnt_dof: wp.array[int],
        dof_body: wp.array[int],
        dof_jnt: wp.array[int],
        dof_parent: wp.array[int],
        ancestry: wp.array2d[int],
        first: wp.array[int],
        second: wp.array[int],
        solref: wp.array2d[wp.vec2],
        solimp: wp.array2d[vec5],
        eq_data: wp.array2d[vec12],
        equalities: wp.array[int],
        qvel: wp.array2d[float],
        active: wp.array2d[bool],
        xpos: wp.array2d[wp.vec3],
        xquat: wp.array2d[wp.quat],
        xmat: wp.array2d[wp.mat33],
        subtree_com: wp.array2d[wp.vec3],
        cdof: wp.array2d[wp.spatial_vector],
        cvel: wp.array2d[wp.spatial_vector],
        cdof_dot: wp.array2d[wp.spatial_vector],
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
        wp.atomic_add(ne, world, nrow)
        row = wp.atomic_add(nrows, world, nrow)
        # As in the rigid solver, a block ending exactly at the budget is dropped too.
        if row >= maxrows - nrow:
            return
        if wp.static(sparse and newton):
            block = wp.atomic_add(nblocks, world, 1)
            block_start[world, block] = row
            block_size[world, block] = nrow

        data = eq_data[world % eq_data.shape[0], eq]
        anchor1 = wp.vec3(data[0], data[1], data[2])
        anchor2 = wp.vec3(data[3], data[4], data[5])
        body1 = first[eq]
        body2 = second[eq]
        # Weld rows: orientation target, its conjugated reference and rates.
        target = wp.quat(1.0, 0.0, 0.0, 0.0)
        frame = wp.quat(1.0, 0.0, 0.0, 0.0)
        target_rate = wp.quat(0.0, 0.0, 0.0, 0.0)
        frame_rate = wp.quat(0.0, 0.0, 0.0, 0.0)
        relative_spin = wp.vec3(0.0)
        scale = float(1.0)
        if wp.static(weld):
            # rigid stores the body-2 anchor first for welds.
            pos1 = xpos[world, body1] + xmat[world, body1] @ anchor2
            pos2 = xpos[world, body2] + xmat[world, body2] @ anchor1
            relpose = wp.quat(data[6], data[7], data[8], data[9])
            scale = data[10]
            q1 = xquat[world, body1]
            q2 = xquat[world, body2]
            target = _mul_quat(q1, relpose)
            frame = _conjugate(q2)
            spin1 = wp.spatial_top(cvel[world, body1])
            spin2 = wp.spatial_top(cvel[world, body2])
            relative_spin = spin1 - spin2
            target_rate = _mul_quat(_mul_quat(_pure(spin1), q1) * 0.5, relpose)
            frame_rate = _conjugate(_mul_quat(_pure(spin2), q2) * 0.5)
        else:
            pos1 = xpos[world, body1] + xmat[world, body1] @ anchor1
            pos2 = xpos[world, body2] + xmat[world, body2] @ anchor2

        speed_linear = wp.vec3(0.0)
        speed_angular = wp.vec3(0.0)
        shift_linear = wp.vec3(0.0)
        shift_angular = wp.vec3(0.0)
        width = int(0)
        address = int(0)
        da1 = int(0)
        da2 = int(0)
        count = nv
        if wp.static(sparse):
            # Welded bodies share their movable ancestor's DoFs and invweight.
            body1 = welded[body1]
            body2 = welded[body2]
            da1 = body_dof[body1] + body_ndof[body1] - 1
            da2 = body_dof[body2] + body_ndof[body2] - 1
            # The union of both ancestor chains, not stopping at their LCA.
            i = da1
            j = da2
            while i >= 0 or j >= 0:
                k = wp.max(i, j)
                if i == k:
                    i = dof_parent[k]
                if j == k:
                    j = dof_parent[k]
                width += 1
            address = wp.atomic_add(used, world, nrow * width)
            if address + nrow * width > maxnnz:
                # Drop storage for this attempted block, including stale replay metadata.
                for r in range(nrow):
                    nnz[world, row + r] = 0
                    row_start[world, row + r] = 0
                return
            for r in range(nrow):
                nnz[world, row + r] = width
                row_start[world, row + r] = address + r * width
            count = width

        for slot in range(count):
            dof = slot
            if wp.static(sparse):
                dof = wp.max(da1, da2)
                if da1 == dof:
                    da1 = dof_parent[dof]
                if da2 == dof:
                    da2 = dof_parent[dof]
            lin1, ang1, dlin1, dang1 = _point_jacobian(
                root,
                jnt_type,
                jnt_dof,
                dof_body,
                dof_jnt,
                ancestry,
                subtree_com,
                cdof,
                cvel,
                cdof_dot,
                pos1,
                body1,
                dof,
                world,
            )
            lin2, ang2, dlin2, dang2 = _point_jacobian(
                root,
                jnt_type,
                jnt_dof,
                dof_body,
                dof_jnt,
                ancestry,
                subtree_com,
                cdof,
                cvel,
                cdof_dot,
                pos2,
                body2,
                dof,
                world,
            )
            linear = lin1 - lin2
            angular = wp.vec3(0.0)
            if wp.static(weld):
                # d(vec(conj(q2) q1 relpose))/dq = 0.5 vec(conj(q2) (0, w) q1 relpose).
                turn = _mul_quat(_mul_axis(frame, (ang1 - ang2) * scale), target)
                angular = 0.5 * wp.vec3(turn[1], turn[2], turn[3])
            v = qvel[world, dof]
            for r in range(nrow):
                value = float(0.0)
                if r < 3:
                    value = linear[r]
                else:
                    value = angular[r - 3]
                if wp.static(sparse):
                    entry = address + r * width + slot
                    columns[world, 0, entry] = dof
                    jacobian[world, 0, entry] = value
                else:
                    jacobian[world, row + r, dof] = value
            speed_linear += linear * v
            speed_angular += angular * v
            shift_linear += (dlin1 - dlin2) * v
            shift_angular += (dang1 - dang2) * v

        separation = pos1 - pos2
        rotation = wp.vec3(0.0)
        gap = wp.length(separation)
        if wp.static(weld):
            error = _mul_quat(frame, target)
            rotation = wp.vec3(error[1], error[2], error[3]) * scale
            gap = wp.sqrt(wp.length_sq(separation) + wp.length_sq(rotation))

        iw = world % body_invweight.shape[0]
        dt = timestep[world % timestep.shape[0]]
        ref = solref[world % solref.shape[0], eq]
        profile = solimp[world % solimp.shape[0], eq]
        weight = body_invweight[iw, body1][0] + body_invweight[iw, body2][0]
        for r in range(3):
            _equality_row(
                flags,
                world,
                dt,
                row + r,
                separation[r],
                gap,
                weight,
                ref,
                profile,
                speed_linear[r],
                shift_linear[r],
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
        if wp.static(weld):
            # d/dt vec(conj(q2) q1 relpose) differentiated once more along qvel.
            t1 = _mul_quat(_mul_quat(frame_rate, _pure(relative_spin)), target)
            t2 = _mul_quat(_mul_quat(frame, _pure(shift_angular)), target)
            t3 = _mul_quat(_mul_quat(frame, _pure(relative_spin)), target_rate)
            rotation_shift = (
                wp.vec3(
                    t1[1] + t2[1] + t3[1],
                    t1[2] + t2[2] + t3[2],
                    t1[3] + t2[3] + t3[3],
                )
                * 0.5
                * scale
            )
            weight = body_invweight[iw, body1][1] + body_invweight[iw, body2][1]
            for r in range(3):
                _equality_row(
                    flags,
                    world,
                    dt,
                    row + 3 + r,
                    rotation[r],
                    gap,
                    weight,
                    ref,
                    profile,
                    speed_angular[r],
                    rotation_shift[r],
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


def append_body_equalities(m, d, prefix, outputs):
    """Append active connect blocks, then weld blocks, as the rigid solver orders them."""
    newton = m.opt.solver == types.SolverType.NEWTON
    for weld, equalities in ((False, m.eq_connect_adr), (True, m.eq_wld_adr)):
        if not equalities.size:
            continue
        wp.launch(
            _body_equality(weld, m.is_sparse, newton),
            (d.nworld, equalities.size),
            inputs=[
                *prefix,
                m.body_rootid,
                m.body_weldid,
                m.body_dofnum,
                m.body_dofadr,
                m.body_invweight0,
                m.jnt_type,
                m.jnt_dofadr,
                m.dof_bodyid,
                m.dof_jntid,
                m.dof_parentid,
                m.body_isdofancestor,
                m.eq_obj1id,
                m.eq_obj2id,
                m.eq_solref,
                m.eq_solimp,
                m.eq_data,
                equalities,
                d.qvel,
                d.eq_active,
                d.xpos,
                d.xquat,
                d.xmat,
                d.subtree_com,
                d.cdof,
                d.cvel,
                d.cdof_dot,
                d.njmax,
                d.njmax_nnz,
            ],
            outputs=[d.ne, *outputs],
            device=d.nefc.device,
        )
