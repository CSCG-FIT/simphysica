# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local the rigid solver implicitfast substep for the admitted rigid profile.

the rigid solver supplies the compiled Model/Data containers, put_model/put_data
and I/O. Every stage of a substep is local and runs in the order of
the rigid solver ``forward.step``: the position stage (kinematics, subtree
COM and spatial inertia, composite inertia, native collision, constraint
rows, transmission), the velocity stage, servo actuation, the
damping-coupled smooth acceleration, the constraint solve with no-slip and
the position/velocity advance. When Newton supplies the contacts
(``run_collision_detection`` off) the native collision stage is skipped.

The coupled acceleration solves the constraints with H = M - dt * df/dv and
integrates that acceleration once, as the adapted backend has done since
the rigid solver (see ``rigid_acceleration``). A model using a feature none
of the local stages implement is rejected by ``validate_model`` with an
``UnsupportedModelError`` naming it; nothing falls back to the rigid solver.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

import numpy as np
import warp as wp

from .constraint_assembly import make_constraint
from .constraint_noslip import NoslipWorkspace, noslip
from .constraint_solve import solve
from .hessian_solve import supports_direction
from .inertia import prepare_inertia_blocks
from .rigid_acceleration import assemble_smooth_force, effective_inertia
from .rigid_advance import advance
from .rigid_block_solve import prepare_block_solve
from .rigid_broadphase import FILTERS, nxn_broadphase
from .rigid_com import com_pos
from .rigid_convex import convex_narrowphase
from .rigid_kinematics import kinematics
from .rigid_mass import assemble_crb
from .rigid_primitive import primitive_narrowphase
from .rigid_sap import sap_broadphase
from .rigid_transmission import prepare_joint_transmission, transmission
from .rigid_types import (
    BiasType,
    BroadphaseType,
    CollisionContext,
    ConeType,
    DisableBit,
    DynType,
    EnableBit,
    GainType,
    GeomType,
    IntegratorType,
    JointType,
    SolverContext,
    SolverType,
    TrnType,
)
from .rigid_velocity import fwd_velocity
from .servo_actuation import fwd_actuation


class UnsupportedModelError(NotImplementedError):
    """The compiled model uses a feature the local the rigid solver step lacks."""


# the rigid solver collision_driver.RIGID_COLLISION_TABLE, without height fields
# (rejected below). Box-box is primitive when native CCD is disabled.
_PRIMITIVE = (
    (GeomType.PLANE, GeomType.SPHERE),
    (GeomType.PLANE, GeomType.CAPSULE),
    (GeomType.PLANE, GeomType.ELLIPSOID),
    (GeomType.PLANE, GeomType.CYLINDER),
    (GeomType.PLANE, GeomType.BOX),
    (GeomType.PLANE, GeomType.MESH),
    (GeomType.SPHERE, GeomType.SPHERE),
    (GeomType.SPHERE, GeomType.CAPSULE),
    (GeomType.SPHERE, GeomType.CYLINDER),
    (GeomType.SPHERE, GeomType.BOX),
    (GeomType.CAPSULE, GeomType.CAPSULE),
    (GeomType.CAPSULE, GeomType.BOX),
)
_CONVEX = (
    (GeomType.SPHERE, GeomType.ELLIPSOID),
    (GeomType.SPHERE, GeomType.MESH),
    (GeomType.CAPSULE, GeomType.ELLIPSOID),
    (GeomType.CAPSULE, GeomType.CYLINDER),
    (GeomType.CAPSULE, GeomType.MESH),
    (GeomType.ELLIPSOID, GeomType.ELLIPSOID),
    (GeomType.ELLIPSOID, GeomType.CYLINDER),
    (GeomType.ELLIPSOID, GeomType.BOX),
    (GeomType.ELLIPSOID, GeomType.MESH),
    (GeomType.CYLINDER, GeomType.CYLINDER),
    (GeomType.CYLINDER, GeomType.BOX),
    (GeomType.CYLINDER, GeomType.MESH),
    (GeomType.BOX, GeomType.MESH),
    (GeomType.MESH, GeomType.MESH),
)
_BOX_BOX = (GeomType.BOX, GeomType.BOX)
_GEOMS = (GeomType.HFIELD, GeomType.SDF, GeomType.FLEX)


def _names(values, enum):
    return ", ".join(sorted({enum(int(v)).name for v in values}))


def unsupported_features(m, native_opt=None):
    """Return one description per feature of ``m`` the local step lacks.

    ``native_opt`` is the CPU ``mjOption``; the rigid solver omits its
    actuator-group mask from the device model.
    """
    found = []
    opt = m.opt
    if opt.integrator != IntegratorType.IMPLICITFAST:
        found.append(f"integrator {IntegratorType(opt.integrator).name}")
    if opt.enableflags & EnableBit.SLEEP:
        found.append("sleeping (SLEEP enable flag)")
    if opt.enableflags & EnableBit.ENERGY:
        found.append("energy computation (ENERGY enable flag)")
    if opt.deterministic:
        found.append("deterministic mode (opt.deterministic)")
    if opt.solver not in (SolverType.NEWTON, SolverType.CG):
        found.append(f"constraint solver {opt.solver}")
    if opt.cone not in (ConeType.PYRAMIDAL, ConeType.ELLIPTIC):
        found.append(f"friction cone {opt.cone}")
    if opt.broadphase not in tuple(BroadphaseType):
        found.append(f"broadphase {opt.broadphase}")
    if int(opt.broadphase_filter) & ~int(FILTERS):
        found.append(f"broadphase filter {int(opt.broadphase_filter)}")
    for count, name in (
        (m.ntendon, "tendons"),
        (m.nflex, "flexes"),
        (m.nhfield, "height fields"),
        (m.nsensor, "sensors"),
        (m.ncam, "cameras"),
        (m.nlight, "lights"),
        (m.nplugin, "plugins"),
        (m.na, "actuator activation states"),
        (m.nhistory, "actuator control history"),
        (m.nacttrnbody, "body-transmission (adhesion) actuators"),
    ):
        if count:
            found.append(f"{name} ({count})")
    if m.ngeom:
        kinds = m.geom_type.numpy()
        if np.isin(kinds, _GEOMS).any():
            found.append(
                "geom types " + _names(kinds[np.isin(kinds, _GEOMS)], GeomType)
            )
    if m.has_sdf_geom:
        found.append("rigid SDF geoms")
    if m.has_fluid:
        found.append("fluid forces")
    if m.flg_adhesion:
        found.append("adhesion")
    callbacks = ("passive", "control", "act_dyn", "act_gain", "act_bias", "sensor")
    for name in (*callbacks, "contactfilter"):
        if getattr(m.callback, name):
            found.append(f"{name} callback")
    if native_opt is not None and native_opt.disableactuator:
        found.append("actuator group disabling (opt.disableactuator)")
    bodies = m.eq_connect_adr.size + m.eq_wld_adr.size
    if m.neq != m.eq_jnt_adr.size + bodies:
        found.append("tendon or flex equality constraints")
    if bodies and m.nsite:
        found.append("connect/weld equality constraints with sites")
    if m.nu:
        trn = m.actuator_trntype.numpy()
        if (trn != TrnType.JOINT).any():
            found.append(
                "actuator transmissions " + _names(trn[trn != TrnType.JOINT], TrnType)
            )
        else:
            joint = m.jnt_type.numpy()[m.actuator_trnid.numpy()[:, 0]]
            other = joint[~np.isin(joint, (JointType.HINGE, JointType.SLIDE))]
            if other.size:
                found.append("actuators on joints " + _names(other, JointType))
        for kinds, allowed, enum, name in (
            (m.actuator_dyntype, (DynType.NONE,), DynType, "actuator dynamics"),
            (
                m.actuator_gaintype,
                (GainType.FIXED, GainType.AFFINE),
                GainType,
                "actuator gains",
            ),
            (
                m.actuator_biastype,
                (BiasType.NONE, BiasType.AFFINE),
                BiasType,
                "actuator biases",
            ),
        ):
            values = kinds.numpy()
            other = values[~np.isin(values, allowed)]
            if other.size:
                found.append(f"{name} {_names(other, enum)}")
        if (m.actuator_ctrlnum.numpy() != 1).any():
            found.append("multi-input actuators")
    if opt.solver == SolverType.NEWTON and not supports_direction(m):
        found.append(
            f"nv {m.nv} above the local Newton direction solve (nv_pad {m.nv_pad})"
        )
    return found


def validate_model(m, native_opt=None):
    """Raise UnsupportedModelError naming every feature the local step lacks."""
    found = unsupported_features(m, native_opt)
    if found:
        raise UnsupportedModelError(
            "The local rigid step does not implement: " + "; ".join(found)
        )


def collision_tables(m):
    """Convex and primitive pair lists, honoring the NATIVECCD box-box switch."""
    primitive = list(_PRIMITIVE)
    convex = list(_CONVEX)
    if m.opt.disableflags & DisableBit.NATIVECCD:
        primitive.append(_BOX_BOX)
    else:
        convex.append(_BOX_BOX)
    return convex, primitive


def collision(m, d, ctx):
    """Native broadphase and narrowphase into d.contact (collision_driver.collision)."""
    if d.naconmax == 0 or m.opt.disableflags & (
        DisableBit.CONSTRAINT | DisableBit.CONTACT
    ):
        d.nacon.zero_()
        return
    d.ncollision.zero_()
    d.nacon.zero_()
    if m.opt.broadphase == BroadphaseType.NXN:
        nxn_broadphase(m, d, ctx)
    else:
        sap_broadphase(m, d, ctx)
    convex, primitive = collision_tables(m)
    convex_narrowphase(m, d, ctx, convex)
    primitive_narrowphase(m, d, ctx, primitive)


def collision_context(naconmax, device=None):
    """Fixed broadphase pair storage, allocated outside any graph capture."""
    return CollisionContext(
        collision_pair=wp.empty(naconmax, dtype=wp.vec2i, device=device),
        collision_pairid=wp.empty(naconmax, dtype=wp.vec2i, device=device),
        collision_worldid=wp.empty(naconmax, dtype=int, device=device),
    )


def solver_context(m, d):
    """Constraint-solve workspace of the rigid solver layout for (m, d)."""
    nworld, nv, pad, rows = d.nworld, m.nv, m.nv_pad, d.njmax
    device = d.qacc.device
    newton = m.opt.solver == SolverType.NEWTON
    cg = m.opt.solver == SolverType.CG
    incremental = newton and m.opt.cone != ConeType.ELLIPTIC

    def empty(shape, dtype=float, keep=True):
        # Unused workspace keeps its world axis with empty trailing axes.
        if not keep:
            shape = (shape[0],) + (0,) * (len(shape) - 1)
        return wp.empty(shape, dtype=dtype, device=device)

    def zeros(shape, dtype=float):
        return wp.zeros(shape, dtype=dtype, device=device)

    return SolverContext(
        Jaref=empty((nworld, rows)),
        search_dot=empty((nworld,)),
        done=empty((nworld,), bool),
        grad=zeros((nworld, pad)),
        grad_dot=empty((nworld,)),
        newton_decrement=empty((nworld,)),
        Mgrad=empty((nworld, pad), keep=cg),
        search=empty((nworld, nv)),
        mv=empty((nworld, nv)),
        jv=empty((nworld, rows)),
        quad=empty((nworld, rows), wp.vec3),
        alpha=empty((nworld,)),
        grad_scale=empty((nworld,)),
        improvement=empty((nworld,)),
        ls_exhausted=zeros((nworld,), bool),
        search_unchanged=empty((nworld,), bool),
        prev_grad=empty((nworld, nv), keep=cg),
        prev_Mgrad=empty((nworld, nv), keep=cg),
        beta=empty((nworld,)) if cg else empty((0,)),
        h=empty((nworld, pad, pad), keep=newton),
        hfactor=empty((nworld, pad, pad), keep=newton and nv > 32),
        quad_changed_ids=empty((nworld, rows), int, keep=incremental),
        quad_changed_count=empty((nworld,), int) if incremental else empty((0,), int),
        state_changed_count=empty((nworld,), int) if incremental else empty((0,), int),
        solve_ld_scratch=None,
        inertia_scale=empty((nworld,)),
    )


class PositionStage:
    """Local forward.fwd_position(factorize=False) for one (model, data) pair.

    Kinematics, subtree COM and spatial inertia, composite inertia, native
    collision (when enabled), constraint rows and joint transmission.
    Workspace is allocated here, outside graph capture.
    """

    def __init__(self, m, d):
        self.collision = collision_context(d.naconmax, d.qpos.device)
        self.offsets = prepare_joint_transmission(m)

    def __call__(self, m, d):
        kinematics(m, d)
        com_pos(m, d)
        assemble_crb(m, d)
        if m.opt.run_collision_detection:
            collision(m, d, self.collision)
        make_constraint(m, d)
        transmission(m, d, self.offsets)


class RigidStep:
    """One validated model's substep with all workspace allocated up front.

    ``kinematic`` is Newton's (rigid DOF -> Newton DOF map, DOF -> body map,
    live body flags): kinematic bodies' locking armature is excluded from the
    solver and no-slip convergence scale. ``block_solve`` partitions elliptic
    Newton directions of multi-tree models into exact small components.
    Construct outside graph capture; calls are capture- and replay-safe.
    """

    def __init__(self, m, d, *, native_opt=None, kinematic=None, block_solve=False):
        validate_model(m, native_opt)
        self.kinematic = kinematic
        self.position = PositionStage(m, d)
        self.factor_solve = prepare_inertia_blocks(m)
        self.damped = wp.empty_like(d.M)
        self.solver = solver_context(m, d) if d.njmax and m.nv else None
        self.blocks = prepare_block_solve(m, d) if block_solve else None
        self.noslip = NoslipWorkspace(m, d) if d.njmax and m.nv else None

    def __call__(self, m, d):
        if m.opt.run_rne_postconstraint or (
            m.sensor_rne_postconstraint and not m.opt.disableflags & DisableBit.SENSOR
        ):
            raise UnsupportedModelError(
                "The local rigid step does not implement post-constraint "
                "RNE (body_qdd / body_parent_f state outputs)"
            )
        if m.opt.broadphase not in tuple(BroadphaseType):
            raise UnsupportedModelError(f"broadphase {m.opt.broadphase}")
        self.position(m, d)
        d.energy.zero_()
        fwd_velocity(m, d)
        fwd_actuation(m, d)
        self.acceleration(m, d)
        self.constraint_solve(m, d)
        advance(m, d, d.qacc)

    def acceleration(self, m, d):
        # The derivative reads M, so assemble H in a separate buffer, then copy
        # it into M's fixed storage for already captured CUDA graphs.
        effective_inertia(m, d, self.damped)
        wp.copy(d.M, self.damped)
        assemble_smooth_force(m, d)
        self.factor_solve(m, d, d.M, d.qLD, d.qLDiagInv, d.qacc_smooth, d.qfrc_smooth)

    def constraint_solve(self, m, d):
        if self.solver is None:
            wp.copy(d.qacc, d.qacc_smooth)
            d.solver_niter.zero_()
            return
        solve(m, d, self.solver, kinematic=self.kinematic, blocks=self.blocks)
        if m.opt.noslip_iterations > 0:
            noslip(m, d, self.noslip, kinematic=self.kinematic)
