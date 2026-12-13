# SPDX-FileCopyrightText: Copyright 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Model constants of a compiled rigid model (the rigid solver ``set_const``).

Fixed constants: subtree masses and primitive geom bounds. Length ranges of
joint transmissions. qpos0 constants: equality anchors and relative
weld poses, DOF and body inverse weights and actuator acceleration. These feed
constraint impedance and the joint-limit solref scaling.

The qpos0 pose uses the local position stage (kinematics, subtree COM,
composite inertia, factorization and joint transmission). The inverse mass
matrix is assembled once from nv backsolves of the live factor; every weight
is a quadratic form of it. Values agree with ``mj_setConst`` up to float32
rounding; summation order differs from the per-row upstream solves. See
LICENSE.MuJoCo-Warp for the reference implementation.
"""

import numpy as np
import warp as wp

from .contact_math import MINVAL
from .inertia import prepare_inertia_blocks, solve_inertia
from .rigid_com import com_pos
from .rigid_kinematics import _compose, kinematics
from .rigid_mass import assemble_crb
from .rigid_transmission import prepare_joint_transmission, transmission
from .rigid_types import (
    MAXVAL,
    EqType,
    GeomType,
    JointType,
    ObjType,
    TrnType,
    vec12,
)


def unsupported_constants(m):
    """Features whose qpos0 constants are not computed locally."""
    found = [
        name
        for count, name in (
            (m.opt.deterministic, "deterministic mode"),
            (m.ntendon, "tendons"),
            (m.nflex, "flexes"),
            (m.nhfield, "height fields"),
            (m.ncam, "cameras"),
            (m.nlight, "lights"),
            (m.nacttrnbody, "body-transmission actuators"),
        )
        if count
    ]
    if (
        m.nactuator
        and not np.isin(
            m.actuator_trntype.numpy(), (TrnType.JOINT, TrnType.JOINTINPARENT)
        ).all()
    ):
        found.append("non-joint actuator transmissions")
    return found


def _check_constants(m):
    from .rigid_step import UnsupportedModelError

    found = unsupported_constants(m)
    if found:
        raise UnsupportedModelError(
            "Local rigid model constants do not implement: " + "; ".join(found)
        )


def prepare_constants(m):
    """Topology-only preparation (host reads) for set_const_0, once per model."""
    _check_constants(m)
    return prepare_inertia_blocks(m), prepare_joint_transmission(m)


@wp.kernel(enable_backward=False)
def _init_subtreemass(mass: wp.array2d[float], subtree: wp.array2d[float]):
    w, b = wp.tid()
    subtree[w % subtree.shape[0], b] = mass[w % mass.shape[0], b]


@wp.kernel(enable_backward=False)
def _accumulate_subtreemass(
    nodes: wp.array[int], parent: wp.array[int], subtree: wp.array2d[float]
):
    w, k = wp.tid()
    body = nodes[k]
    if body != 0:
        wp.atomic_add(subtree, w, parent[body], subtree[w, body])


@wp.kernel(enable_backward=False)
def _geom_bound(
    geom_type: wp.array[int],
    size_out: wp.array2d[wp.vec3],
    aabb_out: wp.array3d[wp.vec3],
    rbound_out: wp.array2d[float],
):
    w, g = wp.tid()
    kind = geom_type[g]
    if kind == GeomType.MESH or kind == GeomType.SDF:
        return  # mesh and SDF geoms keep their compiled mesh bounds
    sw = w % size_out.shape[0]
    size = size_out[sw, g]
    lo = wp.vec3(0.0)
    hi = wp.vec3(0.0)
    rbound = float(0.0)
    if kind == GeomType.PLANE:
        lo = wp.vec3(-MAXVAL)
        hi = wp.vec3(MAXVAL, MAXVAL, 0.0)
    else:
        hi = size
        if kind == GeomType.SPHERE:
            hi = wp.vec3(size[0])
            rbound = size[0]
        elif kind == GeomType.CAPSULE:
            hi = wp.vec3(size[0], size[0], size[0] + size[1])
            rbound = size[0] + size[1]
        elif kind == GeomType.CYLINDER:
            hi = wp.vec3(size[0], size[0], size[1])
            rbound = wp.sqrt(size[0] * size[0] + size[1] * size[1])
        elif kind == GeomType.ELLIPSOID:
            rbound = wp.max(wp.max(size[0], size[1]), size[2])
        elif kind == GeomType.BOX:
            rbound = wp.length(size)
        lo = -hi
    aw = w % aabb_out.shape[0]
    aabb_out[aw, g, 0] = 0.5 * (hi + lo)
    aabb_out[aw, g, 1] = 0.5 * (hi - lo)
    rbound_out[w % rbound_out.shape[0], g] = rbound


@wp.kernel(enable_backward=False)
def _length_range(
    trntype: wp.array[int],
    trnid: wp.array[wp.vec2i],
    gear: wp.array2d[wp.spatial_vector],
    jnt_limited: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    out: wp.array2d[wp.vec2],
):
    w, a = wp.tid()
    kind = trntype[a]
    target = trnid[a][0]
    scale = gear[w % gear.shape[0], a][0]
    span = wp.vec2(0.0)
    limited = False
    if kind == TrnType.JOINT or kind == TrnType.JOINTINPARENT:
        if jnt_limited[target]:
            span = jnt_range[w % jnt_range.shape[0], target]
            limited = True
    if limited:
        if scale > 0.0:
            span = wp.vec2(span[0] * scale, span[1] * scale)
        else:
            span = wp.vec2(span[1] * scale, span[0] * scale)
    out[w, a] = span


@wp.kernel(enable_backward=False)
def _reference_pose(
    qpos0: wp.array2d[float],
    mocapid: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    qpos: wp.array2d[float],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
):
    w, b = wp.tid()
    # One thread per body also copies the coordinates with the same index.
    if b < qpos.shape[1]:
        qpos[w, b] = qpos0[w % qpos0.shape[0], b]
    if b < mocapid.shape[0] and mocapid[b] >= 0:
        mocap_pos[w, mocapid[b]] = body_pos[w % body_pos.shape[0], b]
        mocap_quat[w, mocapid[b]] = body_quat[w % body_quat.shape[0], b]


@wp.kernel(enable_backward=False)
def _equality_reference(
    eq_type: wp.array[int],
    obj1: wp.array[int],
    obj2: wp.array[int],
    objtype: wp.array[int],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    xmat: wp.array2d[wp.mat33],
    eq_data: wp.array2d[vec12],
):
    """Connect anchor in body2, and the qpos0 pose of welds marked in data[11]."""
    w, e = wp.tid()
    if objtype[e] != ObjType.BODY:
        return
    data = eq_data[w, e]
    a = obj1[e]
    b = obj2[e]
    if eq_type[e] == EqType.CONNECT:
        point = xpos[w, a] + xmat[w, a] @ wp.vec3(data[0], data[1], data[2])
        local = wp.transpose(xmat[w, b]) @ (point - xpos[w, b])
    elif eq_type[e] == EqType.WELD and data[11] != 0.0:
        point = xpos[w, b] + xmat[w, b] @ wp.vec3(data[0], data[1], data[2])
        local = wp.transpose(xmat[w, a]) @ (point - xpos[w, a])
        qa = xquat[w, a]
        relative = _compose(wp.quat(qa[0], -qa[1], -qa[2], -qa[3]), xquat[w, b])
        for i in range(4):
            data[6 + i] = relative[i]
    else:
        return
    for i in range(3):
        data[3 + i] = local[i]
    eq_data[w, e] = data


@wp.kernel(enable_backward=False)
def _unit_column(column: int, rhs: wp.array2d[float]):
    w, i = wp.tid()
    rhs[w, i] = wp.where(i == column, 1.0, 0.0)


@wp.kernel(enable_backward=False)
def _store_column(column: int, x: wp.array2d[float], inverse: wp.array3d[float]):
    w, i = wp.tid()
    inverse[w, i, column] = x[w, i]


@wp.kernel(enable_backward=False)
def _dof_invweight(
    dof_jntid: wp.array[int],
    jnt_type: wp.array[int],
    jnt_dofadr: wp.array[int],
    inverse: wp.array3d[float],
    out: wp.array2d[float],
):
    w, dof = wp.tid()
    joint = dof_jntid[dof]
    kind = jnt_type[joint]
    first = jnt_dofadr[joint]
    if kind == JointType.FREE and dof >= first + 3:
        first += 3  # free joints average translations and rotations separately
    value = inverse[w, dof, dof]
    if kind == JointType.FREE or kind == JointType.BALL:
        value = wp.static(1.0 / 3.0) * (
            inverse[w, first, first]
            + inverse[w, first + 1, first + 1]
            + inverse[w, first + 2, first + 2]
        )
    out[w, dof] = value


@wp.func
def _body_rows(axis: wp.spatial_vector, offset: wp.vec3) -> wp.spatial_vector:
    # Point Jacobian (translation) at the body COM, then rotation.
    angular = wp.spatial_top(axis)
    return wp.spatial_vector(
        wp.spatial_bottom(axis) + wp.cross(angular, offset), angular
    )


@wp.kernel(enable_backward=False)
def _body_invweight(
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofadr: wp.array[int],
    body_dofnum: wp.array[int],
    dof_parentid: wp.array[int],
    subtree_com: wp.array2d[wp.vec3],
    xipos: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    inverse: wp.array3d[float],
    out: wp.array2d[wp.vec2],
):
    """Mean diagonal of J M^-1 J' over translation and rotation rows."""
    w, body = wp.tid()
    if body == 0 or body_weldid[body] == 0:
        out[w, body] = wp.vec2(0.0)
        return
    owner = body
    while owner > 0 and body_dofnum[owner] == 0:
        owner = body_parentid[owner]
    if owner == 0:
        out[w, body] = wp.vec2(0.0)  # a mocap tree: no DOF moves this body
        return
    offset = xipos[w, body] - subtree_com[w, body_rootid[body]]
    last = body_dofadr[owner] + body_dofnum[owner] - 1
    diagonal = wp.spatial_vector()
    i = last
    while i >= 0:
        product = wp.spatial_vector()  # row i of M^-1 J'
        j = last
        while j >= 0:
            product += inverse[w, i, j] * _body_rows(cdof[w, j], offset)
            j = dof_parentid[j]
        diagonal += wp.cw_mul(_body_rows(cdof[w, i], offset), product)
        i = dof_parentid[i]
    third = wp.static(1.0 / 3.0)
    translation = third * (diagonal[0] + diagonal[1] + diagonal[2])
    rotation = third * (diagonal[3] + diagonal[4] + diagonal[5])
    # A degenerate component borrows the other one.
    if translation < MINVAL and rotation > MINVAL:
        translation = rotation
    elif rotation < MINVAL and translation > MINVAL:
        rotation = translation
    out[w, body] = wp.vec2(translation, rotation)


@wp.kernel(enable_backward=False)
def _actuator_acc0(
    nv: int,
    rownnz: wp.array2d[int],
    rowadr: wp.array2d[int],
    colind: wp.array2d[int],
    moment: wp.array2d[float],
    inverse: wp.array3d[float],
    out: wp.array2d[float],
):
    """Acceleration norm |M^-1 moment| of a unit actuator force."""
    w, a = wp.tid()
    start = rowadr[w, a]
    total = float(0.0)
    for i in range(nv):
        accel = float(0.0)
        for k in range(start, start + rownnz[w, a]):
            accel += inverse[w, i, colind[w, k]] * moment[w, k]
        total += accel * accel
    out[w, a] = wp.sqrt(total)


def set_const_fixed(m, d):
    """Subtree masses and the bounds of primitive geoms."""
    device = m.body_mass.device
    subtree = m.body_subtreemass
    nworld = subtree.shape[0]
    wp.launch(
        _init_subtreemass,
        (nworld, m.nbody),
        inputs=[m.body_mass],
        outputs=[subtree],
        device=device,
    )
    for nodes in reversed(m.body_tree):
        wp.launch(
            _accumulate_subtreemass,
            (nworld, nodes.size),
            inputs=[nodes, m.body_parentid],
            outputs=[subtree],
            device=device,
        )
    if m.ngeom:
        shape = max(
            m.geom_size.shape[0],
            m.geom_aabb.shape[0],
            m.geom_rbound.shape[0],
        )
        wp.launch(
            _geom_bound,
            (shape, m.ngeom),
            inputs=[m.geom_type],
            outputs=[m.geom_size, m.geom_aabb, m.geom_rbound],
            device=device,
        )


def set_length_range(m, d, index=-1):
    """Actuator length ranges from limited joint ranges, scaled by gear."""
    if m.nu == 0:
        return
    wp.launch(
        _length_range,
        (d.nworld, m.nu),
        inputs=[
            m.actuator_trntype,
            m.actuator_trnid,
            m.actuator_gear,
            m.jnt_limited,
            m.jnt_range,
        ],
        outputs=[m.actuator_lengthrange],
        device=m.actuator_gear.device,
    )


def _position(m, d, scratch, stages):
    factor, offsets = stages
    kinematics(m, d)
    com_pos(m, d)
    assemble_crb(m, d)
    scratch.zero_()
    factor(m, d, d.M, d.qLD, d.qLDiagInv, scratch[0], scratch[1])
    transmission(m, d, offsets)


def set_const_0(m, d, restore=True, stages=None):
    """Constants of the qpos0 pose; restores the position stage at d.qpos.

    ``stages`` is ``prepare_constants(m)``, prepared here when omitted.
    """
    if stages is None:
        stages = prepare_constants(m)
    device = d.qpos.device
    nworld = d.nworld
    qpos = wp.clone(d.qpos)
    mocap = (wp.clone(d.mocap_pos), wp.clone(d.mocap_quat)) if m.nmocap else None
    scratch = wp.zeros((2, nworld, m.nv), dtype=float, device=device)
    wp.launch(
        _reference_pose,
        (nworld, max(m.nbody, m.nq)),
        inputs=[m.qpos0, m.body_mocapid, m.body_pos, m.body_quat],
        outputs=[d.qpos, d.mocap_pos, d.mocap_quat],
        device=device,
    )
    _position(m, d, scratch, stages)
    if m.neq:
        wp.launch(
            _equality_reference,
            m.eq_data.shape[:1] + (m.neq,),
            inputs=[
                m.eq_type,
                m.eq_obj1id,
                m.eq_obj2id,
                m.eq_objtype,
                d.xpos,
                d.xquat,
                d.xmat,
            ],
            outputs=[m.eq_data],
            device=device,
        )
    if m.nv:
        inverse = wp.empty((nworld, m.nv, m.nv), dtype=float, device=device)
        x, y = scratch[0], scratch[1]
        for column in range(m.nv):
            wp.launch(
                _unit_column,
                (nworld, m.nv),
                inputs=[column],
                outputs=[y],
                device=device,
            )
            solve_inertia(m, d, x, y)
            wp.launch(
                _store_column,
                (nworld, m.nv),
                inputs=[column, x],
                outputs=[inverse],
                device=device,
            )
        wp.launch(
            _dof_invweight,
            (m.dof_invweight0.shape[0], m.nv),
            inputs=[m.dof_jntid, m.jnt_type, m.jnt_dofadr, inverse],
            outputs=[m.dof_invweight0],
            device=device,
        )
        wp.launch(
            _body_invweight,
            (m.body_invweight0.shape[0], m.nbody),
            inputs=[
                m.body_parentid,
                m.body_rootid,
                m.body_weldid,
                m.body_dofadr,
                m.body_dofnum,
                m.dof_parentid,
                d.subtree_com,
                d.xipos,
                d.cdof,
                inverse,
            ],
            outputs=[m.body_invweight0],
            device=device,
        )
        if m.nu:
            wp.launch(
                _actuator_acc0,
                (m.actuator_acc0.shape[0], m.nu),
                inputs=[
                    m.nv,
                    d.moment_rownnz,
                    d.moment_rowadr,
                    d.moment_colind,
                    d.actuator_moment,
                    inverse,
                ],
                outputs=[m.actuator_acc0],
                device=device,
            )
    else:
        m.body_invweight0.zero_()
    wp.copy(d.qpos, qpos)
    if mocap is not None:
        wp.copy(d.mocap_pos, mocap[0])
        wp.copy(d.mocap_quat, mocap[1])
    if restore:
        _position(m, d, scratch, stages)
