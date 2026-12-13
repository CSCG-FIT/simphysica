# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Derived rigid model parameters in the local model conversion.

Newton converts its model into the rigid solver fields with a family of update
kernels. Most copy fields, change storage order or compose the authored joint
frames (model I/O). Two derive new physical quantities and are local here,
with the launch signatures and host preparation of the local unchanged:

- principal body inertia and its frame, from the Newton inertia tensor;
- joint-limit solref scaled by ``dof_invweight0`` so rigid effective limit
  stiffness equals Newton's force-space ``joint_limit_ke``/``joint_limit_kd``.

``rigid_solver.RigidSolver`` overrides the two Newton methods that launch
them with :func:`update_inertial_properties` and
:func:`update_solref_from_invweight0`; Newton's module is left untouched.
"""

import warnings

import numpy as np
import warp as wp

from .contact_math import NEWTON_MINVAL, vec5

DEFAULT_LIMIT_GAIN_RTOL = 1e-5
DEFAULT_LIMIT_KD = 100.0
DEFAULT_LIMIT_KE = 2500.0
DEFAULT_LIMIT_SOLREF_DAMPRATIO = 1.0
DEFAULT_LIMIT_SOLREF_TIMECONST = 0.02
SOLREF_MODE_FORCE_SPACE = 0
SOLREF_MODE_RAW = 1
SOLREF_MODE_DEFAULT = 2


@wp.func
def _solref(ke: float, kd: float) -> wp.vec2:
    # Direct stiffness/damping as rigid positive (timeconst, dampratio).
    if ke > 0.0 and kd > 0.0:
        return wp.vec2(2.0 / (kd * 1.0), kd / 2.0 * wp.sqrt(1.0 / ke))
    return wp.vec2(DEFAULT_LIMIT_SOLREF_TIMECONST, DEFAULT_LIMIT_SOLREF_DAMPRATIO)


@wp.kernel
def jnt_solref_from_invweight0(
    rigid_jnt_to_dof: wp.array2d[wp.int32],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_limit_solref: wp.array[wp.vec2],
    joint_limit_solref_mode: wp.array[wp.int32],
    jnt_dofadr: wp.array[wp.int32],
    dof_invweight0: wp.array2d[float],
    jnt_solimp: wp.array2d[vec5],
    jnt_solref: wp.array2d[wp.vec2],
):
    """rigid limit stiffness is k / (invweight0 (1 - dmax)); cancel that factor."""
    world, joint = wp.tid()
    dof = rigid_jnt_to_dof[world, joint]
    if dof < 0:
        return
    mode = SOLREF_MODE_FORCE_SPACE
    if joint_limit_solref_mode:
        mode = joint_limit_solref_mode[dof]
    if joint_limit_solref:
        raw = joint_limit_solref[dof]
        # Without a mode field, a nonzero authored solreflimit is raw.
        if joint_limit_solref_mode:
            if mode == SOLREF_MODE_RAW:
                jnt_solref[world, joint] = raw
                return
        elif raw[0] != 0.0 or raw[1] != 0.0:
            jnt_solref[world, joint] = raw
            return
    ke = joint_limit_ke[dof]
    kd = joint_limit_kd[dof]
    default = wp.vec2(DEFAULT_LIMIT_SOLREF_TIMECONST, DEFAULT_LIMIT_SOLREF_DAMPRATIO)
    if (
        mode == SOLREF_MODE_DEFAULT
        and wp.abs(ke - DEFAULT_LIMIT_KE) <= DEFAULT_LIMIT_GAIN_RTOL * DEFAULT_LIMIT_KE
        and wp.abs(kd - DEFAULT_LIMIT_KD) <= DEFAULT_LIMIT_GAIN_RTOL * DEFAULT_LIMIT_KD
    ):
        jnt_solref[world, joint] = default  # unedited imported rigid default
        return
    if ke <= 0.0 or kd <= 0.0:
        jnt_solref[world, joint] = default
        return
    invweight = dof_invweight0[world, jnt_dofadr[joint]]
    dmax = jnt_solimp[world, joint][1]
    factor = float(1.0)
    if invweight > 0.0 and dmax < 1.0:
        factor = invweight * (1.0 - dmax)
    jnt_solref[world, joint] = _solref(
        wp.max(ke * factor, NEWTON_MINVAL), wp.max(kd * factor, NEWTON_MINVAL)
    )


@wp.kernel
def body_inertia(
    rigid_body_to_model: wp.array2d[wp.int32],
    body_inertia: wp.array[wp.mat33f],
    body_inertia_out: wp.array2d[wp.vec3f],
    body_iquat_out: wp.array2d[wp.quatf],
):
    """Principal moments in descending order and a proper scalar-first frame."""
    world, body = wp.tid()
    source = rigid_body_to_model[world, body]
    if source < 0:
        return
    vectors, values = wp.eig3(body_inertia[source])
    rows = wp.transpose(vectors)  # eigenvectors as rows, sorted with their values
    for i in range(2):
        for j in range(2 - i):
            if values[j] < values[j + 1]:
                value = values[j]
                values[j] = values[j + 1]
                values[j + 1] = value
                row = rows[j]
                rows[j] = rows[j + 1]
                rows[j + 1] = row
    frame = wp.transpose(rows)
    if wp.determinant(frame) < 0.0:
        # A reflection has no quaternion; flip the third axis.
        frame = wp.mat33(
            frame[0, 0],
            frame[0, 1],
            -frame[0, 2],
            frame[1, 0],
            frame[1, 1],
            -frame[1, 2],
            frame[2, 0],
            frame[2, 1],
            -frame[2, 2],
        )
    q = wp.normalize(wp.quat_from_matrix(frame))
    body_inertia_out[world, body] = values
    body_iquat_out[world, body] = wp.quat(q[3], q[0], q[1], q[2])


@wp.kernel
def _update_body_mass_ipos(
    rigid_body_to_model: wp.array2d[wp.int32],
    body_com: wp.array[wp.vec3f],
    body_mass: wp.array[float],
    body_gravcomp: wp.array[float],
    body_ipos_out: wp.array2d[wp.vec3f],
    body_mass_out: wp.array2d[float],
    body_gravcomp_out: wp.array2d[float],
):
    world, body = wp.tid()
    source = rigid_body_to_model[world, body]
    if source < 0:
        return
    body_ipos_out[world, body] = body_com[source]
    body_mass_out[world, body] = body_mass[source]
    if body_gravcomp:
        body_gravcomp_out[world, body] = body_gravcomp[source]


def update_inertial_properties(solver) -> None:
    """Update rigid body mass, COM, gravity compensation, and principal inertia."""
    model = solver.model
    if model.body_count == 0:
        return
    attrs = getattr(model, "rigid", None)
    gravcomp = getattr(attrs, "gravcomp", None) if attrs is not None else None
    dims = tuple(solver.rigid_body_to_model.shape)
    rigid_m = solver.rigid_model
    wp.launch(
        _update_body_mass_ipos,
        dim=dims,
        inputs=[solver.rigid_body_to_model, model.body_com, model.body_mass, gravcomp],
        outputs=[rigid_m.body_ipos, rigid_m.body_mass, rigid_m.body_gravcomp],
        device=model.device,
    )
    wp.launch(
        body_inertia,
        dim=dims,
        inputs=[solver.rigid_body_to_model, model.body_inertia],
        outputs=[rigid_m.body_inertia, rigid_m.body_iquat],
        device=model.device,
    )


def update_solref_from_invweight0(solver) -> None:
    """the local ``RigidSolver._update_solref_from_invweight0`` (the rigid solver).

    Host preparation is Newton's: an edited unedited-default mode becomes
    force-space and authored raw values are validated once per notify. The
    scaling itself is :func:`jnt_solref_from_invweight0`.
    """
    model = solver.model
    njnt = solver.rigid_jnt_to_dof.shape[1]
    if njnt == 0 or model.joint_limit_ke is None:
        return
    attrs = getattr(model, "rigid", None)
    solref = getattr(attrs, "solreflimit", None) if attrs is not None else None
    mode = getattr(attrs, "solreflimit_mode", None) if attrs is not None else None
    if mode is not None:
        modes = mode.numpy()
        default = modes == SOLREF_MODE_DEFAULT
        if np.any(default):
            ke, kd = model.joint_limit_ke.numpy(), model.joint_limit_kd.numpy()
            tol = dict(rtol=DEFAULT_LIMIT_GAIN_RTOL, atol=0.0)
            edited = default & (
                ~np.isclose(ke, DEFAULT_LIMIT_KE, **tol)
                | ~np.isclose(kd, DEFAULT_LIMIT_KD, **tol)
            )
            if np.any(edited):
                modes = np.array(modes, copy=True)
                modes[edited] = SOLREF_MODE_FORCE_SPACE
                mode.assign(modes.astype(np.int32, copy=False))
    if (
        mode is not None
        and solref is not None
        and not solver._raw_solreflimit_validated
    ):
        modes, raw = mode.numpy(), solref.numpy()
        is_raw = modes == SOLREF_MODE_RAW
        if np.any(is_raw):
            tc, dr = raw[is_raw, 0], raw[is_raw, 1]
            both_zero = (tc == 0.0) & (dr == 0.0)  # rigid inherit-default sentinel
            invalid = (
                (tc == 0.0) | (dr == 0.0) | (np.sign(tc) != np.sign(dr))
            ) & ~both_zero
            if np.any(invalid):
                bad = np.flatnonzero(is_raw)[invalid]
                warnings.warn(
                    f"Authored rigid.solreflimit has invalid components at DOF indices "
                    f"{bad.tolist()}: expected two same-sign non-zero values; the rigid "
                    "solver will silently misbehave (divide-by-zero or disabled limit) "
                    "until corrected.",
                    stacklevel=3,
                )
        solver._raw_solreflimit_validated = True
    rigid_m = solver.rigid_model
    wp.launch(
        jnt_solref_from_invweight0,
        dim=(solver.rigid_jnt_to_dof.shape[0], njnt),
        inputs=[
            solver.rigid_jnt_to_dof,
            model.joint_limit_ke,
            model.joint_limit_kd,
            solref,
            mode,
            rigid_m.jnt_dofadr,
            rigid_m.dof_invweight0,
            rigid_m.jnt_solimp,
        ],
        outputs=[rigid_m.jnt_solref],
        device=model.device,
    )
