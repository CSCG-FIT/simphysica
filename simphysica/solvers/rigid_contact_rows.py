# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Rigid contact EFC row allocation and the rigid solver contact siblings.

Contacts arrive from collision detection in the shared global contact buffer.
Allocate their rows after limits, using the same per-world row and CSR counters.
Contact row speeds include both relative body motion and moving-surface slip;
contact-specific weights, targets and adhesion then complete each row.
"""

from functools import lru_cache

import warp as wp

from . import rigid_types as types
from .rigid_types import vec5
from .row_impedance import write_row


@wp.func
def _relative_width(
    body0: int,
    body1: int,
    weld: wp.array[int],
    start: wp.array[int],
    count: wp.array[int],
    parent: wp.array[int],
):
    # Welded bodies share their movable ancestor's DoFs. The two paths agree
    # beyond their common ancestor, whose motion cancels in the contact frame.
    a = weld[body0]
    b = weld[body1]
    i = start[a] + count[a] - 1
    j = start[b] + count[b] - 1
    width = int(0)
    while i != j and (i >= 0 or j >= 0):
        if i > j:
            i = parent[i]
        else:
            j = parent[j]
        width += 1
    return width


@wp.kernel(enable_backward=False)
def add_surface_velocity(
    pyramidal: bool,
    motion: wp.array2d[types.vec6],
    origin: wp.array2d[wp.vec3],
    rotation: wp.array2d[wp.mat33],
    rows: wp.array2d[int],
    count: wp.array[int],
    points: wp.array[wp.vec3],
    dims: wp.array[int],
    worlds: wp.array[int],
    pairs: wp.array[wp.vec2i],
    friction: wp.array[types.vec5],
    frames: wp.array[wp.mat33],
    flags: wp.array[int],
    speed: wp.array2d[float],
):
    c = wp.tid()
    if c >= count[0] or not (flags[c] & types.ContactType.CONSTRAINT):
        return
    if rows[c, 0] < 0 or dims[c] == 1:
        return

    w = worlds[c]
    pose_world = w % origin.shape[0]
    relative = wp.vec3()
    spin = wp.vec3()
    for side in range(2):
        g = pairs[c][side]
        if g >= 0:
            sv = motion[w % motion.shape[0], g]
            moving = False
            for k in range(6):
                moving = moving or sv[k] != 0.0
            if moving:
                R = rotation[pose_world, g]
                omega = R * wp.vec3(sv[3], sv[4], sv[5])
                v = R * wp.vec3(sv[0], sv[1], sv[2])
                point_v = v + wp.cross(omega, points[c] - origin[pose_world, g])
                sign = wp.where(side == 0, -1.0, 1.0)
                relative += sign * point_v
                spin += sign * omega

    # Surface motion changes slip and twist only, never normal or rolling speed.
    basis = frames[c]
    for direction in range(1, wp.min(dims[c], 4)):
        change = wp.dot(basis[0], spin)
        if direction < 3:
            change = wp.dot(basis[direction], relative)
        if pyramidal:
            weighted = change * friction[c][direction - 1]
            plus = rows[c, 2 * direction - 2]
            minus = rows[c, 2 * direction - 1]
            if plus >= 0:
                speed[w, plus] += weighted
            if minus >= 0:
                speed[w, minus] -= weighted
        else:
            row = rows[c, direction]
            if row >= 0:
                speed[w, row] += change


@lru_cache(maxsize=None)
def _contact_update(cone, adhesion_enabled):
    elliptic = cone == types.ConeType.ELLIPTIC

    @wp.kernel(module="unique", enable_backward=False, grid_stride=True)
    def kernel(
        timestep: wp.array[float],
        flags: int,
        invsqrt_ratio: wp.array[float],
        body_weight: wp.array2d[wp.vec2],
        geom_body: wp.array[int],
        address: wp.array2d[int],
        row_velocity: wp.array2d[float],
        count: wp.array[int],
        distance: wp.array[float],
        dimension: wp.array[int],
        margin: wp.array[float],
        worlds: wp.array[int],
        geoms: wp.array[wp.vec2i],
        friction: wp.array[vec5],
        normal_ref: wp.array[wp.vec2],
        friction_ref: wp.array[wp.vec2],
        profile: wp.array[vec5],
        adhesion: wp.array[float],
        contact_flags: wp.array[int],
        kinds: wp.array2d[int],
        owners: wp.array2d[int],
        positions: wp.array2d[float],
        margins: wp.array2d[float],
        diagonals: wp.array2d[float],
        velocities: wp.array2d[float],
        accelerations: wp.array2d[float],
        losses: wp.array2d[float],
    ):
        c, k = wp.tid()
        if c >= count[0] or not (contact_flags[c] & types.ContactType.CONSTRAINT):
            return
        dim = dimension[c]
        width = dim
        if wp.static(not elliptic):
            width = wp.where(dim == 1, 1, 2 * (dim - 1))
        if k >= width:
            return
        row = address[c, k]
        if row < 0:
            return
        world = worlds[c]
        pair = geoms[c]
        w = world % body_weight.shape[0]
        weight = (
            body_weight[w, geom_body[pair[0]]][0]
            + body_weight[w, geom_body[pair[1]]][0]
        )
        ratio = invsqrt_ratio[world % invsqrt_ratio.shape[0]]
        mu = friction[c]
        kind = int(types.ConstraintType.CONTACT_FRICTIONLESS)
        gap = distance[c] - margin[c]
        residual = gap
        ref = normal_ref[c]
        if dim > 1:
            if wp.static(elliptic):
                kind = int(types.ConstraintType.CONTACT_ELLIPTIC)
                if k > 0:
                    # Tangents have damping only, but impedance uses the normal gap.
                    residual = 0.0
                    tangential = friction_ref[c]
                    if tangential[0] != 0.0 or tangential[1] != 0.0:
                        ref = tangential
            else:
                kind = int(types.ConstraintType.CONTACT_PYRAMIDAL)
                weight = weight + mu[0] * mu[0] * weight
                weight = weight * 2.0 * mu[0] * mu[0] * ratio * ratio
        diagonal = write_row(
            flags,
            world,
            timestep[world % timestep.shape[0]],
            row,
            residual,
            gap,
            weight,
            ref,
            profile[c],
            margin[c],
            row_velocity[world, row],
            kind,
            c,
            kinds,
            owners,
            positions,
            margins,
            diagonals,
            velocities,
            accelerations,
            losses,
        )
        if wp.static(elliptic):
            if k > 0:
                # Scale after the scalar regularizer floor, not before it.
                scale = ratio * ratio
                if k > 1:
                    scale *= mu[0] * mu[0] / (mu[k - 1] * mu[k - 1])
                diagonals[world, row] = diagonal / scale
        if wp.static(adhesion_enabled):
            if (
                (k == 0 or wp.static(not elliptic))
                and adhesion[c] != 0.0
                and diagonal > 0.0
            ):
                load = adhesion[c]
                if wp.static(not elliptic):
                    load /= float(width)
                accelerations[world, row] += (1.0 / diagonal) * load

    return kernel


@lru_cache(maxsize=None)
def _reserve_contact_rows(elliptic, sparse, newton, adhesion):
    @wp.kernel(module="unique", enable_backward=False, grid_stride=True)
    def reserve(
        weld: wp.array[int],
        body_ndof: wp.array[int],
        body_dof: wp.array[int],
        dof_parent: wp.array[int],
        geom_body: wp.array[int],
        maxrows: int,
        maxnnz: int,
        active_count: wp.array[int],
        distance: wp.array[float],
        dimension: wp.array[int],
        margin: wp.array[float],
        attraction: wp.array[float],
        worlds: wp.array[int],
        geoms: wp.array[wp.vec2i],
        flags: wp.array[int],
        row_count: wp.array[int],
        address: wp.array2d[int],
        owner: wp.array2d[int],
        block_start: wp.array2d[int],
        block_size: wp.array2d[int],
        block_count: wp.array[int],
        row_width: wp.array2d[int],
        row_start: wp.array2d[int],
        jqvel: wp.array2d[float],
        used: wp.array[int],
    ):
        c = wp.tid()
        if c >= active_count[0] or not (flags[c] & types.ContactType.CONSTRAINT):
            return
        active = distance[c] - margin[c] < 0.0
        if wp.static(adhesion):
            active = active or attraction[c] != 0.0
        if not active:
            return
        n = dimension[c]
        if wp.static(not elliptic):
            n = wp.where(n == 1, 1, 2 * (n - 1))
        world = worlds[c]
        first = wp.atomic_add(row_count, world, n)
        retained = wp.max(0, wp.min(n, maxrows - first))
        for k in range(n):
            if k < retained:
                address[c, k] = first + k
                owner[world, first + k] = c
                if wp.static(sparse):
                    jqvel[world, first + k] = 0.0
            else:
                address[c, k] = -1
        if wp.static(sparse and newton):
            if retained > 0:
                block = wp.atomic_add(block_count, world, 1)
                block_start[world, block] = first
                block_size[world, block] = retained
        if wp.static(sparse):
            pair = geoms[c]
            width = _relative_width(
                geom_body[pair[0]],
                geom_body[pair[1]],
                weld,
                body_dof,
                body_ndof,
                dof_parent,
            )
            # Reserve the full attempted block, even if the row budget clipped it.
            offset = wp.atomic_add(used, world, n * width)
            for k in range(retained):
                if offset + n * width <= maxnnz:
                    row_width[world, first + k] = width
                    row_start[world, first + k] = offset + k * width
                else:
                    # A previous replay may have fit this row in CSR storage.
                    row_width[world, first + k] = 0
                    row_start[world, first + k] = 0

    return reserve


@wp.func
def _frame_component(
    component: int, basis: wp.mat33, linear: wp.vec3, angular: wp.vec3
):
    if component < 3:
        return wp.dot(basis[component], linear)
    return wp.dot(basis[component - 3], angular)


@lru_cache(maxsize=None)
def _contact_jacobian(elliptic, sparse):
    @wp.kernel(module="unique", enable_backward=False)
    def write(
        nv: int,
        root: wp.array[int],
        weld: wp.array[int],
        start: wp.array[int],
        count: wp.array[int],
        parent: wp.array[int],
        ancestry: wp.array2d[int],
        geom_body: wp.array[int],
        axes: wp.array2d[wp.spatial_vector],
        subtree_com: wp.array2d[wp.vec3],
        qvel: wp.array2d[float],
        geoms: wp.array[wp.vec2i],
        point: wp.array[wp.vec3],
        frame: wp.array[wp.mat33],
        dimension: wp.array[int],
        friction: wp.array[types.vec5],
        address: wp.array2d[int],
        owner: wp.array2d[int],
        ne: wp.array[int],
        nf: wp.array[int],
        nl: wp.array[int],
        nefc: wp.array[int],
        width: wp.array2d[int],
        offset: wp.array2d[int],
        columns: wp.array3d[int],
        jacobian: wp.array3d[float],
        jqvel: wp.array2d[float],
    ):
        world, row = wp.tid()
        if row < ne[world] + nf[world] + nl[world] or row >= nefc[world]:
            return
        c = owner[world, row]
        direction = row - address[c, 0]
        g = geoms[c]
        a = weld[geom_body[g[0]]]
        b = weld[geom_body[g[1]]]
        # Motion axes are expressed about the root's COM, in world axes.
        ra = point[c] - subtree_com[world, root[a]]
        rb = point[c] - subtree_com[world, root[b]]
        da = start[a] + count[a] - 1
        db = start[b] + count[b] - 1
        size = nv
        if wp.static(sparse):
            size = width[world, row]
        else:
            # The dense solver also reads the padded columns.
            size = jacobian.shape[2]
        velocity = float(0.0)
        for k in range(size):
            dof = k
            delta = int(0)
            if wp.static(sparse):
                # Descending merge of the two chains, stopping at their LCA
                # (the row width was computed by the same traversal).
                dof = wp.max(da, db)
                if da > db:
                    delta = -1
                    da = parent[da]
                else:
                    delta = 1
                    db = parent[db]
            elif dof < nv:
                delta = ancestry[b, dof] - ancestry[a, dof]
            value = float(0.0)
            if delta != 0:
                axis = axes[world, dof]
                sign = float(delta)
                angular = wp.spatial_top(axis)
                lever = wp.where(delta > 0, rb, ra)
                linear = wp.spatial_bottom(axis) + wp.cross(angular, lever)
                basis = frame[c]
                if wp.static(elliptic):
                    value = sign * _frame_component(direction, basis, linear, angular)
                else:
                    value = wp.dot(basis[0], linear)
                    if dimension[c] > 1:
                        side = direction // 2 + 1
                        mu = friction[c][side - 1]
                        value += wp.where(
                            direction % 2 == 0, mu, -mu
                        ) * _frame_component(side, basis, linear, angular)
                    value *= sign
                velocity += value * qvel[world, dof]
            if wp.static(sparse):
                index = offset[world, row] + k
                columns[world, 0, index] = dof
                jacobian[world, 0, index] = value
            else:
                jacobian[world, row, dof] = value
        jqvel[world, row] = velocity

    return write


def append_contacts(m, d, used, newton):
    """Append rigid contacts to the active limit/friction rows of this step."""
    device = d.nefc.device
    contact, efc = d.contact, d.efc
    cone, sparse = m.opt.cone, m.is_sparse
    elliptic = cone == types.ConeType.ELLIPTIC
    nmaxdim = int(m.nmaxcondim if elliptic else m.nmaxpyramid)
    wp.launch(
        _reserve_contact_rows(elliptic, sparse, newton, m.flg_adhesion),
        d.naconmax,
        inputs=[
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.dof_parentid,
            m.geom_bodyid,
            d.njmax,
            d.njmax_nnz,
            d.nacon,
            contact.dist,
            contact.dim,
            contact.includemargin,
            contact.adhesion,
            contact.worldid,
            contact.geom,
            contact.type,
        ],
        outputs=[
            d.nefc,
            contact.efc_address,
            efc.id,
            efc.jtdaj_adr,
            efc.jtdaj_nrow,
            efc.jtdaj_nblock,
            efc.J_rownnz,
            efc.J_rowadr,
            efc.Jqvel,
            used,
        ],
        device=device,
    )
    if not sparse:
        efc.Jqvel.zero_()
    wp.launch(
        _contact_jacobian(elliptic, sparse),
        (d.nworld, d.njmax),
        inputs=[
            m.nv,
            m.body_rootid,
            m.body_weldid,
            m.body_dofadr,
            m.body_dofnum,
            m.dof_parentid,
            m.body_isdofancestor,
            m.geom_bodyid,
            d.cdof,
            d.subtree_com,
            d.qvel,
            contact.geom,
            contact.pos,
            contact.frame,
            contact.dim,
            contact.friction,
            contact.efc_address,
            efc.id,
            d.ne,
            d.nf,
            d.nl,
            d.nefc,
            efc.J_rownnz,
            efc.J_rowadr,
        ],
        outputs=[efc.J_colind, efc.J, efc.Jqvel],
        device=device,
    )
    if m.flg_surfacevel:
        wp.launch(
            add_surface_velocity,
            d.naconmax,
            inputs=[
                not elliptic,
                m.geom_surfacevel,
                d.geom_xpos,
                d.geom_xmat,
                contact.efc_address,
                d.nacon,
                contact.pos,
                contact.dim,
                contact.worldid,
                contact.geom,
                contact.friction,
                contact.frame,
                contact.type,
            ],
            outputs=[efc.Jqvel],
            device=device,
        )
    wp.launch(
        _contact_update(cone, m.flg_adhesion),
        (d.naconmax, nmaxdim),
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.opt.impratio_invsqrt,
            m.body_invweight0,
            m.geom_bodyid,
            contact.efc_address,
            efc.Jqvel,
            d.nacon,
            contact.dist,
            contact.dim,
            contact.includemargin,
            contact.worldid,
            contact.geom,
            contact.friction,
            contact.solref,
            contact.solreffriction,
            contact.solimp,
            contact.adhesion,
            contact.type,
        ],
        outputs=[
            efc.type,
            efc.id,
            efc.pos,
            efc.margin,
            efc.D,
            efc.vel,
            efc.aref,
            efc.frictionloss,
        ],
        device=device,
    )
