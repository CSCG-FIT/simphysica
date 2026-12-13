# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Newton Model I/O <-> rigid solver coordinates, controls, wrenches and contacts.

Rigid solver integration conventions.
``RigidSolver`` methods that launch them (Apache-2.0). The formulas, frames
and buffer layouts are those of the reference; the solver keeps Newton's and
the rigid solver containers and only the arithmetic runs here.

Supported joints: fixed, revolute, prismatic, free and D6 with at most one
rotation (``supports_coordinates``). Supported actuators: joint position and
velocity targets without ball joints, and direct ctrl (``supports_control``).
Other models keep Newton's converters.
"""

import numpy as np
import warp as wp
from newton import BodyFlags, JointType

from .contact_material import contact_params
from .contact_math import NEWTON_MINVAL, contact_frame, decode_pyramid, safe_div, vec5
from .rigid_types import ConeType

_KINEMATIC = wp.constant(int(BodyFlags.KINEMATIC))
_FORCE_SPACE = wp.constant(0)  # Newton SOLREF_MODE_FORCE_SPACE
_MIN_VALUE = wp.constant(2.220446049250313e-16)  # Newton's MINVAL
_LIMIT_TIMECONST = wp.constant(0.02)  # Newton DEFAULT_LIMIT_SOLREF
_LIMIT_DAMPRATIO = wp.constant(1.0)
_JOINT_TARGET = wp.constant(0)
_GENERATION_SENTINEL = -1


@wp.func
def _wxyz_to_xyzw(q: wp.quat) -> wp.quat:
    return wp.quat(q[1], q[2], q[3], q[0])


@wp.kernel(enable_backward=False)
def _coordinates_to_rigid(
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joints_per_world: int,
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[float],
    rigid_q_start: wp.array[int],
    rigid_qd_start: wp.array[int],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
):
    world, local = wp.tid()
    joint = joints_per_world * world + local
    p = rigid_q_start[local]
    if p < 0:  # loop joint without rigid coordinates
        return
    v = rigid_qd_start[local]
    wq = joint_q_start[joint]
    wv = joint_qd_start[joint]
    if joint_type[joint] == JointType.FREE:
        # rigid stores the world body pose; FREE joints sit at the world root.
        relative = wp.transform(
            wp.vec3(joint_q[wq], joint_q[wq + 1], joint_q[wq + 2]),
            wp.quat(joint_q[wq + 3], joint_q[wq + 4], joint_q[wq + 5], joint_q[wq + 6]),
        )
        pose = joint_X_p[joint] * relative * wp.transform_inverse(joint_X_c[joint])
        x = wp.transform_get_translation(pose)
        r = wp.transform_get_rotation(pose)
        for k in range(3):
            qpos[world, p + k] = x[k]
        qpos[world, p + 3] = r[3]
        qpos[world, p + 4] = r[0]
        qpos[world, p + 5] = r[1]
        qpos[world, p + 6] = r[2]
        # Parent-frame COM twist -> world origin velocity and body angular rate.
        parent = wp.transform_get_rotation(joint_X_p[joint])
        v_com = wp.quat_rotate(
            parent, wp.vec3(joint_qd[wv], joint_qd[wv + 1], joint_qd[wv + 2])
        )
        omega = wp.quat_rotate(
            parent, wp.vec3(joint_qd[wv + 3], joint_qd[wv + 4], joint_qd[wv + 5])
        )
        com = wp.quat_rotate(r, body_com[joint_child[joint]])
        origin = v_com - wp.cross(omega, com)
        body = wp.quat_rotate_inv(r, omega)
        for k in range(3):
            qvel[world, v + k] = origin[k]
            qvel[world, v + 3 + k] = body[k]
    else:
        count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
        for i in range(count):
            ref = float(0.0)
            if dof_ref:
                ref = dof_ref[wv + i]
            qpos[world, p + i] = joint_q[wq + i] + ref
        for i in range(count):
            qvel[world, v + i] = joint_qd[wv + i]


@wp.kernel(enable_backward=False)
def _coordinates_from_rigid(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    joints_per_world: int,
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    dof_ref: wp.array[float],
    body_flags: wp.array[wp.int32],
    joint_q_in: wp.array[float],
    joint_qd_in: wp.array[float],
    rigid_q_start: wp.array[int],
    rigid_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
):
    world, local = wp.tid()
    joint = joints_per_world * world + local
    p = rigid_q_start[local]
    if p < 0:
        return
    v = rigid_qd_start[local]
    wq = joint_q_start[joint]
    wv = joint_qd_start[joint]
    child = joint_child[joint]
    if (body_flags[child] & _KINEMATIC) != 0:
        # rigid does not integrate prescribed bodies: keep the input state.
        for i in range(wq, joint_q_start[joint + 1]):
            joint_q[i] = joint_q_in[i]
        for i in range(wv, joint_qd_start[joint + 1]):
            joint_qd[i] = joint_qd_in[i]
        return
    if joint_type[joint] == JointType.FREE:
        rot = _wxyz_to_xyzw(
            wp.quat(
                qpos[world, p + 3],
                qpos[world, p + 4],
                qpos[world, p + 5],
                qpos[world, p + 6],
            )
        )
        pose = wp.transform(
            wp.vec3(qpos[world, p], qpos[world, p + 1], qpos[world, p + 2]), rot
        )
        relative = wp.transform_inverse(joint_X_p[joint]) * pose * joint_X_c[joint]
        x = wp.transform_get_translation(relative)
        r = wp.transform_get_rotation(relative)
        for k in range(3):
            joint_q[wq + k] = x[k]
        for k in range(4):
            joint_q[wq + 3 + k] = r[k]
        parent = wp.transform_get_rotation(joint_X_p[joint])
        omega = wp.quat_rotate(
            rot, wp.vec3(qvel[world, v + 3], qvel[world, v + 4], qvel[world, v + 5])
        )
        com = wp.quat_rotate(rot, body_com[child])
        origin = wp.vec3(qvel[world, v], qvel[world, v + 1], qvel[world, v + 2])
        v_com = wp.quat_rotate_inv(parent, origin + wp.cross(omega, com))
        w_parent = wp.quat_rotate_inv(parent, omega)
        for k in range(3):
            joint_qd[wv + k] = v_com[k]
            joint_qd[wv + 3 + k] = w_parent[k]
    else:
        count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
        for i in range(count):
            ref = float(0.0)
            if dof_ref:
                ref = dof_ref[wv + i]
            joint_q[wq + i] = qpos[world, p + i] - ref
        for i in range(count):
            joint_qd[wv + i] = qvel[world, v + i]


@wp.kernel(enable_backward=False)
def _actuator_controls(
    source: wp.array[wp.int32],
    newton_index: wp.array[wp.int32],
    target_index: wp.array[wp.int32],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    direct_ctrl: wp.array[float],
    targets_per_world: int,
    dofs_per_world: int,
    ctrls_per_world: int,
    ctrl: wp.array2d[float],
):
    # Sign code of newton_index for joint targets: >= 0 position (slot in
    # target_index), -1 unmapped, <= -2 velocity of dof -(index + 2).
    world, actuator = wp.tid()
    index = newton_index[actuator]
    if source[actuator] == _JOINT_TARGET:
        if index >= 0:
            slot = target_index[actuator]
            if slot < 0:
                return
            target = world * targets_per_world + slot
            if target < joint_target_q.shape[0]:
                ctrl[world, actuator] = joint_target_q[target]
        elif index <= -2:
            ctrl[world, actuator] = joint_target_qd[
                world * dofs_per_world - (index + 2)
            ]
    else:
        slot = world * ctrls_per_world + index
        if slot < direct_ctrl.shape[0]:
            ctrl[world, actuator] = direct_ctrl[slot]


@wp.kernel(enable_backward=False)
def _joint_forces(
    joint_f: wp.array[float],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    body_flags: wp.array[wp.int32],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joints_per_world: int,
    rigid_qd_start: wp.array[int],
    qfrc_applied: wp.array2d[float],
):
    world, local = wp.tid()
    v = rigid_qd_start[local]
    if v < 0:
        return
    joint = joints_per_world * world + local
    count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
    for i in range(count):
        qfrc_applied[world, v + i] = 0.0
    if (body_flags[joint_child[joint]] & _KINEMATIC) != 0:
        return
    # FREE forces are COM wrenches and go to xfrc_applied instead.
    if joint_type[joint] == JointType.FREE:
        return
    wv = joint_qd_start[joint]
    for i in range(count):
        qfrc_applied[world, v + i] = joint_f[wv + i]


@wp.kernel(enable_backward=False)
def _body_wrenches(
    rigid_body_to_model: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_f: wp.array[wp.spatial_vector],
    xfrc_applied: wp.array2d[wp.spatial_vector],
):
    world, rigid_body = wp.tid()
    body = rigid_body_to_model[world, rigid_body]
    if body < 0 or (body_flags[body] & _KINEMATIC) != 0:
        xfrc_applied[world, rigid_body] = wp.spatial_vector()
        return
    xfrc_applied[world, rigid_body] = body_f[body]


@wp.kernel(enable_backward=False)
def _free_joint_wrenches(
    rigid_body_to_model: wp.array2d[wp.int32],
    body_flags: wp.array[wp.int32],
    body_free_qd_start: wp.array[wp.int32],
    joint_f: wp.array[float],
    xfrc_applied: wp.array2d[wp.spatial_vector],
):
    world, rigid_body = wp.tid()
    body = rigid_body_to_model[world, rigid_body]
    if body < 0 or (body_flags[body] & _KINEMATIC) != 0:
        return
    s = body_free_qd_start[body]
    if s < 0:
        return
    force = wp.vec3(joint_f[s], joint_f[s + 1], joint_f[s + 2])
    torque = wp.vec3(joint_f[s + 3], joint_f[s + 4], joint_f[s + 5])
    wrench = xfrc_applied[world, rigid_body]
    xfrc_applied[world, rigid_body] = wp.spatial_vector(
        wp.spatial_top(wrench) + force, wp.spatial_bottom(wrench) + torque
    )


@wp.kernel(enable_backward=False)
def _invert_shape_map(
    rigid_geom_to_shape: wp.array2d[wp.int32],
    shape_to_rigid_geom: wp.array[wp.int32],
):
    world, geom = wp.tid()
    shape = rigid_geom_to_shape[world, geom]
    if shape >= 0:
        shape_to_rigid_geom[shape] = geom


@wp.func
def _force_space_solref(ke: float, kd: float) -> wp.vec2:
    # Stiffness and damping to (timeconst, dampratio) with d(width) = d(r) = 1.
    if ke > 0.0 and kd > 0.0:
        return wp.vec2(2.0 / kd, kd / 2.0 * wp.sqrt(1.0 / ke))
    return wp.vec2(_LIMIT_TIMECONST, _LIMIT_DAMPRATIO)


@wp.func
def _surface_geometry(
    tid: int,
    shape_a: int,
    shape_b: int,
    body_a: int,
    body_b: int,
    body_q: wp.array[wp.transform],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    offset0: wp.array[wp.vec3],
    offset1: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_margin: wp.array[float],
):
    """rigid separation and midpoint of the effective contact surfaces."""
    X_a = wp.transform_identity()
    X_b = wp.transform_identity()
    if body_a >= 0:
        X_a = body_q[body_a]
    if body_b >= 0:
        X_b = body_q[body_b]
    # Newton offsets include artificial shape margins; rigid adds its own.
    radius_a = margin0[tid] - shape_margin[shape_a]
    radius_b = margin1[tid] - shape_margin[shape_b]
    offset_a = offset0[tid] * safe_div(radius_a, margin0[tid], NEWTON_MINVAL)
    offset_b = offset1[tid] * safe_div(radius_b, margin1[tid], NEWTON_MINVAL)
    a = wp.transform_point(X_a, point0[tid])
    b = wp.transform_point(X_b, point1[tid])
    surface_a = wp.transform_point(X_a, point0[tid] + offset_a)
    surface_b = wp.transform_point(X_b, point1[tid] + offset_b)
    dist = wp.dot(normal[tid], b - a) - (radius_a + radius_b)
    return dist, 0.5 * (surface_a + surface_b)


@wp.kernel(enable_backward=False)
def _pack_contacts(
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    geom_bodyid: wp.array[int],
    body_weldid: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_solref_mode: wp.array[wp.int32],
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    rigid_contact_stiffness: wp.array[float],
    rigid_contact_damping: wp.array[float],
    rigid_contact_friction: wp.array[float],
    shape_margin: wp.array[float],
    bodies_per_world: int,
    shape_to_rigid_geom: wp.array[wp.int32],
    naconmax: int,
    nacon: wp.array[int],
    contact_dist: wp.array[float],
    contact_pos: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin: wp.array[float],
    contact_friction: wp.array[vec5],
    contact_solref: wp.array[wp.vec2],
    contact_solreffriction: wp.array[wp.vec2],
    contact_solimp: wp.array[vec5],
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_efc_address: wp.array2d[int],
    contact_worldid: wp.array[int],
    ncollision: wp.array[int],
    contact_generation: wp.array[wp.int32],
    last_contact_generation: wp.array[wp.int32],
    tid_to_cid: wp.array[wp.int32],
    last_nacon_count: wp.array[wp.int32],
):
    # nacon is zeroed before launch. A new contact generation takes the full
    # path and records tid -> cid; later substeps of the same generation only
    # refresh the pose-dependent distance and position (Newton's fast path).
    tid = wp.tid()
    count = rigid_contact_count[0]
    shape_a = rigid_contact_shape0[tid]
    shape_b = rigid_contact_shape1[tid]
    if contact_generation[0] == last_contact_generation[0]:
        if tid == 0:
            ncollision[0] = 0
            nacon[0] = last_nacon_count[0]
        cid = tid_to_cid[tid]
        if cid < 0 or cid >= naconmax or shape_a < 0 or shape_b < 0:
            return
        dist, pos = _surface_geometry(
            tid,
            shape_a,
            shape_b,
            shape_body[shape_a],
            shape_body[shape_b],
            body_q,
            rigid_contact_point0,
            rigid_contact_point1,
            rigid_contact_normal,
            rigid_contact_offset0,
            rigid_contact_offset1,
            rigid_contact_margin0,
            rigid_contact_margin1,
            shape_margin,
        )
        contact_dist[cid] = dist
        contact_pos[cid] = pos
        for i in range(contact_efc_address.shape[1]):
            contact_efc_address[cid, i] = -1
        return

    if tid == 0:
        if count > naconmax:
            wp.printf(
                "Number of Newton contacts (%d) exceeded rigid contact limit (%d). Increase nconmax.\n",
                count,
                naconmax,
            )
        ncollision[0] = 0
    count = wp.min(count, naconmax)
    if tid >= count or shape_a < 0 or shape_b < 0:
        tid_to_cid[tid] = -1
        return
    geom_a = shape_to_rigid_geom[shape_a]
    geom_b = shape_to_rigid_geom[shape_b]
    body_a = shape_body[shape_a]
    body_b = shape_body[shape_b]
    rigid_body_a = geom_bodyid[geom_a]
    rigid_body_b = geom_bodyid[geom_b]
    # Static, kinematic or world-welded on both sides: degenerate rows, skip.
    fixed_a = (
        body_a < 0
        or (body_flags[body_a] & _KINEMATIC) != 0
        or body_weldid[rigid_body_a] == 0
    )
    fixed_b = (
        body_b < 0
        or (body_flags[body_b] & _KINEMATIC) != 0
        or body_weldid[rigid_body_b] == 0
    )
    if fixed_a and fixed_b:
        tid_to_cid[tid] = -1
        return
    dist, pos = _surface_geometry(
        tid,
        shape_a,
        shape_b,
        body_a,
        body_b,
        body_q,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_normal,
        rigid_contact_offset0,
        rigid_contact_offset1,
        rigid_contact_margin0,
        rigid_contact_margin1,
        shape_margin,
    )
    geoms = wp.vec2i(geom_a, geom_b)
    world = body_a // bodies_per_world
    if body_a < 0:
        world = body_b // bodies_per_world
    margin, _gap, dim, friction, solref, solreffriction, solimp, mix = contact_params(
        geom_condim,
        geom_priority,
        geom_solmix,
        geom_solref,
        geom_solimp,
        geom_friction,
        geom_margin,
        geom_gap,
        geoms,
        world,
    )
    if shape_solref_mode:
        if (
            shape_solref_mode[shape_a] == _FORCE_SPACE
            and shape_solref_mode[shape_b] == _FORCE_SPACE
        ):
            # Combined two-body stiffness, mixed like the other materials.
            ke = (
                mix * shape_material_ke[shape_a]
                + (1.0 - mix) * shape_material_ke[shape_b]
            )
            kd = (
                mix * shape_material_kd[shape_a]
                + (1.0 - mix) * shape_material_kd[shape_b]
            )
            inv_a = float(0.0)
            inv_b = float(0.0)
            if body_a >= 0:
                inv_a = body_invweight0[world, rigid_body_a][0]
            if body_b >= 0:
                inv_b = body_invweight0[world, rigid_body_b][0]
            inverse_mass = inv_a + inv_b
            dmax = solimp[1]
            if inverse_mass > 0.0 and dmax < 1.0:
                factor = inverse_mass * (1.0 - dmax)
                solref = _force_space_solref(
                    wp.max(ke * factor, _MIN_VALUE), wp.max(kd * factor, _MIN_VALUE)
                )
    if rigid_contact_stiffness:
        # Per-contact stiffness/damping as a linear law at rest.
        ke = rigid_contact_stiffness[tid]
        if ke > 0.0:
            imp = solimp[1]
            solimp = vec5(imp, imp, 0.001, 1.0, 0.5)
            ke = ke * (1.0 - imp)
            kd = rigid_contact_damping[tid]
            if kd > 0.0:
                timeconst = 2.0 / kd
                solref = wp.vec2(timeconst, wp.sqrt(1.0 / (timeconst * timeconst * ke)))
            else:
                solref = wp.vec2(wp.sqrt(1.0 / ke), 1.0)
        scale = rigid_contact_friction[tid]
        if scale > 0.0:
            friction = vec5(
                friction[0] * scale,
                friction[1] * scale,
                friction[2],
                friction[3],
                friction[4],
            )
    cid = wp.atomic_add(nacon, 0, 1)
    if cid >= naconmax:
        tid_to_cid[tid] = -1
        return
    tid_to_cid[tid] = cid
    contact_dist[cid] = dist
    contact_pos[cid] = pos
    contact_frame_out[cid] = contact_frame(rigid_contact_normal[tid])
    contact_geom[cid] = geoms
    contact_worldid[cid] = world
    contact_includemargin[cid] = margin
    contact_dim[cid] = dim
    contact_friction[cid] = friction
    contact_solref[cid] = solref
    contact_solreffriction[cid] = solreffriction
    contact_solimp[cid] = solimp
    for i in range(contact_efc_address.shape[1]):
        contact_efc_address[cid, i] = -1


@wp.kernel(enable_backward=False)
def _remember_contact_count(
    nacon: wp.array[wp.int32],
    last_nacon_count: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    last_contact_generation: wp.array[wp.int32],
):
    # Separate launch: every packing thread has read the old generation.
    last_nacon_count[0] = nacon[0]
    last_contact_generation[0] = contact_generation[0]


@wp.func
def _constraint_contact_force(
    cone: int,
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    force: wp.array2d[float],
    njmax: int,
    count: wp.array[int],
    world: int,
    contact: int,
    world_frame: bool,
) -> wp.spatial_vector:
    result = wp.spatial_vector()
    if contact >= 0 and contact < count[0] and address[contact, 0] >= 0:
        if cone == ConeType.PYRAMIDAL:
            result = decode_pyramid(
                njmax,
                force[world],
                address[contact, 0],
                friction[contact],
                dim[contact],
            )
        else:
            for i in range(dim[contact]):
                row = address[contact, i]
                if row >= 0 and row < njmax:
                    result[i] = force[world, row]
    if world_frame:
        result = wp.spatial_vector(
            wp.spatial_top(result) @ frame[contact],
            wp.spatial_bottom(result) @ frame[contact],
        )
    return result


def _export_kernel():
    @wp.kernel(enable_backward=False)
    def export(
        rigid_geom_to_shape: wp.array2d[wp.int32],
        cone: int,
        nacon: wp.array[wp.int32],
        pos: wp.array[wp.vec3],
        frame: wp.array[wp.mat33f],
        friction: wp.array[vec5],
        dist: wp.array[float],
        dim: wp.array[int],
        geom: wp.array[wp.vec2i],
        efc_address: wp.array2d[int],
        worldid: wp.array[wp.int32],
        adhesion: wp.array[float],
        efc_force: wp.array2d[float],
        geom_bodyid: wp.array[int],
        xpos: wp.array2d[wp.vec3],
        xquat: wp.array2d[wp.quatf],
        njmax: int,
        rigid_contact_count: wp.array[wp.int32],
        rigid_contact_shape0: wp.array[wp.int32],
        rigid_contact_shape1: wp.array[wp.int32],
        rigid_contact_point0: wp.array[wp.vec3],
        rigid_contact_point1: wp.array[wp.vec3],
        rigid_contact_normal: wp.array[wp.vec3],
        contact_force: wp.array[wp.spatial_vector],
    ):
        i = wp.tid()
        count = nacon[0]
        if i == 0:
            rigid_contact_count[0] = count
        if i >= count:
            return
        w = worldid[i]
        g = geom[i]
        normal = frame[i][0]
        rigid_contact_shape0[i] = rigid_geom_to_shape[w, g[0]]
        rigid_contact_shape1[i] = rigid_geom_to_shape[w, g[1]]
        rigid_contact_normal[i] = normal
        # Newton stores each side's surface point in its body frame.
        X_a = wp.transform_identity()
        X_b = wp.transform_identity()
        body_a = geom_bodyid[g[0]]
        body_b = geom_bodyid[g[1]]
        if body_a > 0:
            X_a = wp.transform(xpos[w, body_a], _wxyz_to_xyzw(xquat[w, body_a]))
        if body_b > 0:
            X_b = wp.transform(xpos[w, body_b], _wxyz_to_xyzw(xquat[w, body_b]))
        half = 0.5 * dist[i] * normal
        rigid_contact_point0[i] = wp.transform_point(
            wp.transform_inverse(X_a), pos[i] - half
        )
        rigid_contact_point1[i] = wp.transform_point(
            wp.transform_inverse(X_b), pos[i] + half
        )
        if contact_force:
            # rigid reports the force on geom 2; Newton stores it on shape 0.
            f = -_constraint_contact_force(
                cone,
                frame,
                friction,
                dim,
                efc_address,
                efc_force,
                njmax,
                nacon,
                w,
                i,
                True,
            )
            if efc_address[i, 0] >= 0:
                # Adhesion pulls along rigid interface normal.
                f += wp.spatial_vector(adhesion[i] * normal, wp.vec3())
            contact_force[i] = f

    return export


_EXPORT = None


def supports_coordinates(model) -> bool:
    """Joint types the coordinate converters and the local FK cover."""
    kinds = model.joint_type.numpy()
    dims = model.joint_dof_dim.numpy()
    simple = np.isin(
        kinds,
        [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC, JointType.FREE],
    )
    return bool(np.all(simple | ((kinds == JointType.D6) & (dims[:, 1] <= 1))))


def supports_control(solver) -> bool:
    """Joint-target and direct actuators without ball-joint axis targets."""
    if solver.rigid_actuator_ctrl_source is None:
        return True
    axes = solver.rigid_actuator_to_target_q_axis_idx
    return axes is None or not np.any(axes.numpy() >= 0)


def update_rigid_coordinates(solver, model, state, data) -> None:
    """Newton joint state into the rigid solver Data, or into a native MjData."""
    joint_q = model.joint_q if state is None else state.joint_q
    joint_qd = model.joint_qd if state is None else state.joint_qd
    dof_ref = getattr(getattr(model, "rigid", None), "dof_ref", None)
    native = not hasattr(data, "nworld")
    if native:
        # One host world; it may be a template of the first Newton world.
        coords = model.joint_coord_count - solver._total_loop_joint_coords
        worlds = model.world_count if len(data.qpos) < coords else 1
        qpos = wp.empty((1, len(data.qpos)), dtype=wp.float32, device=model.device)
        qvel = wp.empty((1, len(data.qvel)), dtype=wp.float32, device=model.device)
        nworld, joints = 1, model.joint_count // worlds
    else:
        qpos, qvel, nworld = data.qpos, data.qvel, data.nworld
        joints = model.joint_count // nworld
    wp.launch(
        _coordinates_to_rigid,
        dim=(nworld, joints),
        inputs=[
            joint_q,
            joint_qd,
            joints,
            model.joint_type,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_dof_dim,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.body_com,
            dof_ref,
            solver.rigid_q_start,
            solver.rigid_qd_start,
        ],
        outputs=[qpos, qvel],
        device=model.device,
    )
    if native:
        data.qpos[:] = qpos.numpy().flatten()[: len(data.qpos)]
        data.qvel[:] = qvel.numpy().flatten()[: len(data.qvel)]


def update_newton_state(solver, fk, model, state, data, state_prev) -> None:
    dof_ref = getattr(getattr(model, "rigid", None), "dof_ref", None)
    wp.launch(
        _coordinates_from_rigid,
        dim=(data.nworld, model.joint_count // data.nworld),
        inputs=[
            data.qpos,
            data.qvel,
            model.joint_count // data.nworld,
            model.joint_type,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_dof_dim,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.body_com,
            dof_ref,
            model.body_flags,
            state_prev.joint_q,
            state_prev.joint_qd,
            solver.rigid_q_start,
            solver.rigid_qd_start,
        ],
        outputs=[state.joint_q, state.joint_qd],
        device=model.device,
    )
    fk.eval(state.joint_q, state.joint_qd, state)


def apply_control(solver, model, state, control, data) -> None:
    """Joint targets, joint forces and body wrenches into ctrl/qfrc/xfrc."""
    if (control is None or control.joint_f is None) and state.body_f is None:
        return
    nworld = data.nworld
    joints_per_world = model.joint_count // nworld
    device = model.device
    if control is not None:
        if (
            solver.rigid_actuator_ctrl_source is not None
            and solver.rigid_actuator_to_model_idx is not None
        ):
            targets = control.joint_target_q
            direct = getattr(getattr(control, "rigid", None), "ctrl", None)
            wp.launch(
                _actuator_controls,
                dim=(nworld, solver.rigid_actuator_ctrl_source.shape[0]),
                inputs=[
                    solver.rigid_actuator_ctrl_source,
                    solver.rigid_actuator_to_model_idx,
                    solver.rigid_actuator_to_model_target_q_idx,
                    targets,
                    control.joint_target_qd,
                    direct,
                    (targets.shape[0] if targets is not None else 0) // nworld,
                    model.joint_dof_count // nworld,
                    (direct.shape[0] // nworld) if direct is not None else 0,
                ],
                outputs=[data.ctrl],
                device=device,
            )
        wp.launch(
            _joint_forces,
            dim=(nworld, joints_per_world),
            inputs=[
                control.joint_f,
                model.joint_type,
                model.joint_child,
                model.body_flags,
                model.joint_qd_start,
                model.joint_dof_dim,
                joints_per_world,
                solver.rigid_qd_start,
            ],
            outputs=[data.qfrc_applied],
            device=device,
        )
    nbody = solver.rigid_body_to_model.shape[1]
    if state.body_f is not None:
        wp.launch(
            _body_wrenches,
            dim=(nworld, nbody),
            inputs=[solver.rigid_body_to_model, model.body_flags, state.body_f],
            outputs=[data.xfrc_applied],
            device=device,
        )
    if control is not None and control.joint_f is not None:
        wp.launch(
            _free_joint_wrenches,
            dim=(nworld, nbody),
            inputs=[
                solver.rigid_body_to_model,
                model.body_flags,
                solver.body_free_qd_start,
                control.joint_f,
            ],
            outputs=[data.xfrc_applied],
            device=device,
        )


def create_inverse_shape_mapping(solver) -> None:
    mapping = solver.rigid_geom_to_shape
    solver.shape_to_rigid_geom = wp.full(
        solver.model.shape_count, -1, dtype=wp.int32, device=solver.model.device
    )
    wp.launch(
        _invert_shape_map,
        dim=mapping.shape,
        inputs=[mapping],
        outputs=[solver.shape_to_rigid_geom],
        device=solver.model.device,
    )


def pack_contacts(solver, model, state_in, contacts) -> None:
    """Newton rigid contacts into the rigid solver contact rows (Newton's cache rules)."""
    if solver.shape_to_rigid_geom is None:
        solver._create_inverse_shape_mapping()
    data = solver.rigid_data
    mjm = solver.rigid_model
    naconmax = data.naconmax
    launch_dim = min(contacts.rigid_contact_max, naconmax)
    # The tid -> cid cache is valid for one Contacts buffer and capacity.
    contacts_id = id(contacts.contact_generation)
    grow = (
        solver._contact_tid_to_cid is None
        or solver._contact_tid_to_cid.shape[0] < launch_dim
    )
    if (
        grow
        or solver._last_contacts_id != contacts_id
        or solver._last_rigid_contact_max != contacts.rigid_contact_max
        or solver._last_naconmax != naconmax
    ):
        if grow:
            solver._contact_tid_to_cid = wp.full(
                launch_dim, -1, dtype=wp.int32, device=model.device
            )
        solver._last_contact_generation.fill_(_GENERATION_SENTINEL)
        solver._last_nacon_count.zero_()
        solver._last_contacts_id = contacts_id
        solver._last_rigid_contact_max = contacts.rigid_contact_max
        solver._last_naconmax = naconmax
    data.nacon.zero_()
    attributes = getattr(model, "rigid", None)
    wp.launch(
        _pack_contacts,
        dim=launch_dim,
        inputs=[
            state_in.body_q,
            model.shape_body,
            model.body_flags,
            mjm.geom_bodyid,
            mjm.body_weldid,
            mjm.body_invweight0,
            mjm.geom_condim,
            mjm.geom_priority,
            mjm.geom_solmix,
            mjm.geom_solref,
            mjm.geom_solimp,
            mjm.geom_friction,
            mjm.geom_margin,
            mjm.geom_gap,
            model.shape_material_ke,
            model.shape_material_kd,
            getattr(attributes, "solref_mode", None),
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_offset0,
            contacts.rigid_contact_offset1,
            contacts.rigid_contact_margin0,
            contacts.rigid_contact_margin1,
            contacts.rigid_contact_stiffness,
            contacts.rigid_contact_damping,
            contacts.rigid_contact_friction,
            model.shape_margin,
            model.body_count // model.world_count,
            solver.shape_to_rigid_geom,
            naconmax,
            data.nacon,
            data.contact.dist,
            data.contact.pos,
            data.contact.frame,
            data.contact.includemargin,
            data.contact.friction,
            data.contact.solref,
            data.contact.solreffriction,
            data.contact.solimp,
            data.contact.dim,
            data.contact.geom,
            data.contact.efc_address,
            data.contact.worldid,
            data.ncollision,
            contacts.contact_generation,
            solver._last_contact_generation,
            solver._contact_tid_to_cid,
            solver._last_nacon_count,
        ],
        device=model.device,
    )
    wp.launch(
        _remember_contact_count,
        dim=1,
        inputs=[
            data.nacon,
            solver._last_nacon_count,
            contacts.contact_generation,
            solver._last_contact_generation,
        ],
        device=model.device,
    )


def export_contacts(solver, contacts) -> None:
    """the rigid solver contacts and their constraint forces into Newton Contacts."""
    global _EXPORT
    if _EXPORT is None:
        _EXPORT = _export_kernel()
    data = solver.rigid_data
    if data.naconmax > contacts.rigid_contact_max:
        raise ValueError(
            f"Rigid naconmax ({data.naconmax}) exceeds contacts.rigid_contact_max "
            f"({contacts.rigid_contact_max}). Create Contacts with at least "
            f"rigid_contact_max={data.naconmax}."
        )
    c = data.contact
    wp.launch(
        _EXPORT,
        dim=data.naconmax,
        inputs=[
            solver.rigid_geom_to_shape,
            solver.rigid_model.opt.cone,
            data.nacon,
            c.pos,
            c.frame,
            c.friction,
            c.dist,
            c.dim,
            c.geom,
            c.efc_address,
            c.worldid,
            c.adhesion,
            data.efc.force,
            solver.rigid_model.geom_bodyid,
            data.xpos,
            data.xquat,
            data.njmax,
        ],
        outputs=[
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_normal,
            contacts.force,
        ],
        device=solver.model.device,
    )
    contacts.n_contacts = data.nacon
