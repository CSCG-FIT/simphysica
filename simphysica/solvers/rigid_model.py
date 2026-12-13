# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local compiled rigid model/data containers and collision pair-table builders."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import warp as wp

from .rigid_topology import padded_sizes
from .rigid_types import (
    BroadphaseType,
    ConeType,
    ContactType,
    DisableBit,
    GeomType,
    vec5,
    vec10,
)


def _upper_tri_index(n: int, i: int, j: int) -> int:
    if j < i:
        i, j = j, i
    return (i * (2 * n - i - 3)) // 2 + j - 1


def _geom_trid_index(i: int, j: int, ntypes: int) -> int:
    if j < i:
        i, j = j, i
    return (i * (2 * ntypes - i - 1)) // 2 + j


def compute_collision_pairs(
    *,
    geom_bodyid: np.ndarray,
    geom_type: np.ndarray,
    geom_contype: np.ndarray,
    geom_conaffinity: np.ndarray,
    body_weldid: np.ndarray,
    body_parentid: np.ndarray,
    body_dofnum: np.ndarray,
    disableflags: int,
    pair_geom1: np.ndarray,
    pair_geom2: np.ndarray,
    exclude_signature: np.ndarray | tuple[int, ...] = (),
) -> dict[str, Any]:
    """Compute broadphase geom-pair tables and pair-type counts on the host."""
    ngeom = int(len(geom_bodyid))
    ntypes = len(GeomType)
    ntri = ntypes * (ntypes + 1) // 2

    if ngeom < 2:
        empty = np.zeros((0, 2), dtype=np.int32)
        return {
            "nxn_geom_pair": empty,
            "nxn_geom_pair_filtered": empty,
            "nxn_pairid": empty,
            "nxn_pairid_filtered": empty,
            "geom_pair_type_count": tuple(0 for _ in range(ntri)),
            "broadphase": BroadphaseType.NXN,
        }

    filterparent = not (int(disableflags) & int(DisableBit.FILTERPARENT))
    geom1, geom2 = np.triu_indices(ngeom, k=1)
    nxn_geom_pair = np.stack((geom1, geom2), axis=1).astype(np.int32, copy=False)

    bodyid1 = geom_bodyid[geom1]
    bodyid2 = geom_bodyid[geom2]
    contype1 = geom_contype[geom1]
    contype2 = geom_contype[geom2]
    conaffinity1 = geom_conaffinity[geom1]
    conaffinity2 = geom_conaffinity[geom2]
    weldid1 = body_weldid[bodyid1]
    weldid2 = body_weldid[bodyid2]
    weld_parentid1 = body_weldid[body_parentid[weldid1]]
    weld_parentid2 = body_weldid[body_parentid[weldid2]]

    self_collision = weldid1 == weldid2
    no_dofs = (body_dofnum[weldid1] == 0) & (body_dofnum[weldid2] == 0)
    parent_child_collision = (
        filterparent
        & (weldid1 != 0)
        & (weldid2 != 0)
        & ((weldid1 == weld_parentid2) | (weldid2 == weld_parentid1))
    )
    mask = ((contype1 & conaffinity2) | (contype2 & conaffinity1)) != 0
    excl_arr = np.asarray(exclude_signature, dtype=np.int64)
    if excl_arr.size > 0:
        b_lo = np.minimum(bodyid1, bodyid2).astype(np.int64)
        b_hi = np.maximum(bodyid1, bodyid2).astype(np.int64)
        exclude = np.isin((b_lo << 16) + b_hi, excl_arr)
    else:
        exclude = np.zeros(len(geom1), dtype=bool)

    nxn_pairid_contact = np.full(len(geom1), -1, dtype=np.int32)
    keep_implicit = (
        mask & ~self_collision & ~no_dofs & ~parent_child_collision & ~exclude
    )
    nxn_pairid_contact[~keep_implicit] = -2

    for i in range(len(pair_geom1)):
        idx = _upper_tri_index(ngeom, int(pair_geom1[i]), int(pair_geom2[i]))
        nxn_pairid_contact[idx] = i

    nxn_pairid_collision = np.full(len(geom1), -1, dtype=np.int32)
    nxn_include = nxn_pairid_contact > -2

    included_count = int(nxn_include.sum())
    if included_count < 250_000:
        broadphase = BroadphaseType.NXN
    elif ngeom < 1000:
        broadphase = BroadphaseType.SAP_TILE
    else:
        broadphase = BroadphaseType.SAP_SEGMENTED

    nxn_geom_pair_filtered = nxn_geom_pair[nxn_include]
    nxn_pairid = np.column_stack((nxn_pairid_contact, nxn_pairid_collision))
    nxn_pairid_filtered = nxn_pairid[nxn_include]

    inc_indices = np.flatnonzero(nxn_include)
    if inc_indices.size > 0:
        pair_type_indices = [
            _geom_trid_index(int(geom_type[geom1[i]]), int(geom_type[geom2[i]]), ntypes)
            for i in inc_indices
        ]
        counts = np.bincount(pair_type_indices, minlength=ntri)
    else:
        counts = np.zeros(ntri, dtype=np.int64)

    return {
        "nxn_geom_pair": nxn_geom_pair,
        "nxn_geom_pair_filtered": nxn_geom_pair_filtered,
        "nxn_pairid": nxn_pairid,
        "nxn_pairid_filtered": nxn_pairid_filtered,
        "geom_pair_type_count": tuple(int(c) for c in counts),
        "broadphase": broadphase,
    }


def rebuild_collision_pairs(
    device_model: Any,
    contype: np.ndarray,
    conaffinity: np.ndarray,
    *,
    exclude_signature: np.ndarray | tuple[int, ...] = (),
) -> dict[str, Any]:
    """Update geom/body collision masks and rebuild broadphase pair tables on device."""
    geom_bodyid = np.asarray(device_model.geom_bodyid.numpy(), dtype=np.int32)
    geom_type = np.asarray(device_model.geom_type.numpy(), dtype=np.int32)
    body_weldid = np.asarray(device_model.body_weldid.numpy(), dtype=np.int32)
    body_parentid = np.asarray(device_model.body_parentid.numpy(), dtype=np.int32)
    body_dofnum = np.asarray(device_model.body_dofnum.numpy(), dtype=np.int32)
    pair_geom1 = np.asarray(device_model.pair_geom1.numpy(), dtype=np.int32)
    pair_geom2 = np.asarray(device_model.pair_geom2.numpy(), dtype=np.int32)
    nbody = int(device_model.nbody)

    contype_i32 = np.asarray(contype, dtype=np.int32)
    conaffinity_i32 = np.asarray(conaffinity, dtype=np.int32)
    body_contype = np.zeros(nbody, dtype=np.int32)
    body_conaffinity = np.zeros(nbody, dtype=np.int32)
    np.bitwise_or.at(body_contype, geom_bodyid, contype_i32)
    np.bitwise_or.at(body_conaffinity, geom_bodyid, conaffinity_i32)

    tables = compute_collision_pairs(
        geom_bodyid=geom_bodyid,
        geom_type=geom_type,
        geom_contype=contype_i32,
        geom_conaffinity=conaffinity_i32,
        body_weldid=body_weldid,
        body_parentid=body_parentid,
        body_dofnum=body_dofnum,
        disableflags=int(device_model.opt.disableflags),
        pair_geom1=pair_geom1,
        pair_geom2=pair_geom2,
        exclude_signature=exclude_signature,
    )

    device = device_model.geom_contype.device
    with wp.ScopedDevice(device):
        device_model.geom_contype = wp.array(contype_i32, dtype=wp.int32)
        device_model.geom_conaffinity = wp.array(conaffinity_i32, dtype=wp.int32)
        device_model.body_contype = wp.array(body_contype, dtype=wp.int32)
        device_model.body_conaffinity = wp.array(body_conaffinity, dtype=wp.int32)
        device_model.nxn_geom_pair = wp.array(tables["nxn_geom_pair"], dtype=wp.vec2i)
        device_model.nxn_geom_pair_filtered = wp.array(
            tables["nxn_geom_pair_filtered"], dtype=wp.vec2i
        )
        device_model.nxn_pairid = wp.array(tables["nxn_pairid"], dtype=wp.vec2i)
        device_model.nxn_pairid_filtered = wp.array(
            tables["nxn_pairid_filtered"], dtype=wp.vec2i
        )
        device_model.geom_pair_type_count = tables["geom_pair_type_count"]
        device_model.opt.broadphase = tables["broadphase"]

    return {
        "body_contype": body_contype,
        "body_conaffinity": body_conaffinity,
        "candidate_pairs": int(tables["nxn_geom_pair_filtered"].shape[0]),
    }


@dataclasses.dataclass
class RigidOption:
    """Simulation options for a compiled rigid model."""

    timestep: wp.array
    tolerance: wp.array
    ls_tolerance: wp.array
    noslip_tolerance: wp.array
    impratio_invsqrt: wp.array
    gravity: wp.array
    integrator: int
    cone: int
    solver: int
    iterations: int
    ls_iterations: int
    noslip_iterations: int
    disableflags: int
    enableflags: int
    broadphase: int
    broadphase_filter: int
    ccd_iterations: int
    ccd_tolerance: wp.array
    run_collision_detection: bool = True
    run_rne_postconstraint: bool = False
    deterministic: bool = False
    graph_conditional: bool = True
    warn_overflow: bool = False


@dataclasses.dataclass
class RigidContact:
    """Device arrays storing active rigid contacts."""

    dist: wp.array
    pos: wp.array
    frame: wp.array
    includemargin: wp.array
    friction: wp.array
    solref: wp.array
    solreffriction: wp.array
    solimp: wp.array
    dim: wp.array
    geom: wp.array
    efc_address: wp.array
    worldid: wp.array
    type: wp.array
    geomcollisionid: wp.array
    adhesion: wp.array


@dataclasses.dataclass
class RigidEfc:
    """Device arrays storing active constraint rows."""

    type: wp.array
    id: wp.array
    J_rownnz: wp.array
    J_rowadr: wp.array
    J_colind: wp.array
    J: wp.array
    pos: wp.array
    margin: wp.array
    D: wp.array
    vel: wp.array
    aref: wp.array
    frictionloss: wp.array
    force: wp.array
    state: wp.array
    Ma: wp.array
    Jqvel: wp.array
    jtdaj_nrow: wp.array
    jtdaj_adr: wp.array
    jtdaj_nblock: wp.array


@dataclasses.dataclass
class RigidBlockDim:
    """Warp block dimensions for tiled rigid kernels."""

    qderiv_cholesky_factor: int = 64
    segmented_sort: int = 128
    update_gradient_grad: int = 64
    update_gradient_JTDAJ_sparse: int = 64
    update_gradient_JTDAJ_dense: int = 64
    update_gradient_cholesky: int = 64
    update_gradient_cholesky_blocked: int = 64
    cholesky_factorize: int = 64
    cholesky_factorize_solve: int = 32
    cholesky_solve: int = 64
    small_cholesky: int = 32
    solve_init_search_cg: int = 64
    solve_beta_accumulate: int = 64
    solve_search_update_cg: int = 64
    linesearch_iterative: int = 64
    nxn_broadphase: int = 64
    convex_ccd: int = 64
    euler_dense: int = 64
    ray: int = 64
    contact_sort: int = 64
    qM_tiles: int = 64
    mul_m_dense: int = 64
    mul_m_sparse: int = 64
    solve_LD_sparse: int = 64
    solve_LD_dense: int = 64
    factor_i_sparse: int = 64
    factor_i_dense: int = 64
    update_constraint_gauss_cost: int = 64
    update_gradient_cholesky_P: int = 64
    constraint_noslip: int = 64


@dataclasses.dataclass
class RigidCallback:
    """Optional callback slots (always None in local rigid mode)."""

    passive: Any = None
    act_gain: Any = None
    act_bias: Any = None
    act_dyn: Any = None
    contactfilter: Any = None
    control: Any = None
    sensor: Any = None


@dataclasses.dataclass
class RigidModel:
    """Compiled GPU rigid model arrays consumed by ``RigidStep`` and local helpers."""

    # Dimensions & flags
    nq: int
    nv: int
    nu: int
    na: int
    nbody: int
    njnt: int
    ngeom: int
    nsite: int
    ncam: int
    nlight: int
    nmesh: int
    nflex: int
    nhfield: int
    ntendon: int
    nsensor: int
    nplugin: int
    nactuator: int
    nacttrnbody: int
    neq: int
    npair: int
    nmocap: int
    nhistory: int
    nC: int
    nv_pad: int
    is_sparse: bool
    has_fluid: bool
    has_sdf_geom: bool
    flg_adhesion: bool
    flg_surfacevel: bool
    nmaxcondim: int
    nmaxpyramid: int
    npolygonmax: int
    nmeshdegmax: int
    sensor_rne_postconstraint: bool
    opt: RigidOption
    block_dim: RigidBlockDim
    callback: RigidCallback

    # Reference coordinates
    qpos0: wp.array
    qpos_spring: wp.array

    # Bodies
    body_parentid: wp.array
    body_rootid: wp.array
    body_weldid: wp.array
    body_jntadr: wp.array
    body_jntnum: wp.array
    body_dofadr: wp.array
    body_dofnum: wp.array
    body_geomadr: wp.array
    body_geomnum: wp.array
    body_mocapid: wp.array
    mocap_bodyid: wp.array
    body_pos: wp.array
    body_quat: wp.array
    body_ipos: wp.array
    body_iquat: wp.array
    body_mass: wp.array
    body_subtreemass: wp.array
    body_inertia: wp.array
    body_invweight0: wp.array
    body_gravcomp: wp.array
    body_contype: wp.array
    body_conaffinity: wp.array
    body_tree: tuple[wp.array, ...]
    body_subtreenum: wp.array
    body_isdofancestor: wp.array

    # Joints
    jnt_type: wp.array
    jnt_qposadr: wp.array
    jnt_dofadr: wp.array
    jnt_bodyid: wp.array
    jnt_limited: wp.array
    jnt_actfrclimited: wp.array
    jnt_actgravcomp: wp.array
    jnt_solref: wp.array
    jnt_solimp: wp.array
    jnt_pos: wp.array
    jnt_axis: wp.array
    jnt_stiffness: wp.array
    jnt_stiffnesspoly: wp.array
    jnt_range: wp.array
    jnt_actfrcrange: wp.array
    jnt_margin: wp.array
    jnt_limited_slide_hinge_adr: wp.array
    jnt_limited_ball_adr: wp.array

    # DOFs
    dof_bodyid: wp.array
    dof_jntid: wp.array
    dof_parentid: wp.array
    dof_treeid: wp.array
    dof_solref: wp.array
    dof_solimp: wp.array
    dof_frictionloss: wp.array
    dof_armature: wp.array
    dof_damping: wp.array
    dof_dampingpoly: wp.array
    dof_invweight0: wp.array
    dof_tri_row: wp.array
    dof_tri_col: wp.array

    # Mass matrix & LDLT topology
    M_rowadr: wp.array
    M_rownnz: wp.array
    M_colind: wp.array
    M_fullm_i: wp.array
    M_fullm_j: wp.array
    M_elemid: wp.array
    M_hinit_i: wp.array
    M_mulm_rowadr: wp.array
    M_mulm_col: wp.array
    M_mulm_madr: wp.array
    qLD_block_total: int
    qLD_block_adr: wp.array
    M_tiles: tuple[Any, ...]
    qLD_updates: tuple[wp.array, ...]

    # Geoms & collision pairs
    geom_type: wp.array
    geom_contype: wp.array
    geom_conaffinity: wp.array
    geom_condim: wp.array
    geom_bodyid: wp.array
    geom_dataid: wp.array
    geom_priority: wp.array
    geom_solmix: wp.array
    geom_solref: wp.array
    geom_solimp: wp.array
    geom_size: wp.array
    geom_aabb: wp.array
    geom_rbound: wp.array
    geom_pos: wp.array
    geom_quat: wp.array
    geom_friction: wp.array
    geom_margin: wp.array
    geom_gap: wp.array
    geom_adhesion: wp.array
    geom_surfacevel: wp.array
    nxn_geom_pair: wp.array
    nxn_geom_pair_filtered: wp.array
    nxn_pairid: wp.array
    nxn_pairid_filtered: wp.array
    geom_pair_type_count: tuple[int, ...]
    exclude_signature: np.ndarray

    # Explicit contact pairs
    pair_dim: wp.array
    pair_geom1: wp.array
    pair_geom2: wp.array
    pair_solref: wp.array
    pair_solreffriction: wp.array
    pair_solimp: wp.array
    pair_margin: wp.array
    pair_gap: wp.array
    pair_friction: wp.array
    pair_adhesion: wp.array

    # Meshes
    mesh_vertadr: wp.array
    mesh_vertnum: wp.array
    mesh_vert: wp.array
    mesh_graphadr: wp.array
    mesh_graph: wp.array
    mesh_polynum: wp.array
    mesh_polyadr: wp.array
    mesh_polynormal: wp.array
    mesh_polyvertadr: wp.array
    mesh_polyvertnum: wp.array
    mesh_polyvert: wp.array
    mesh_polymapadr: wp.array
    mesh_polymapnum: wp.array
    mesh_polymap: wp.array
    mesh_pos: wp.array

    # Sites (empty in current production models, kept for kinematics contract)
    site_bodyid: wp.array
    site_pos: wp.array
    site_quat: wp.array

    # Equalities
    eq_type: wp.array
    eq_obj1id: wp.array
    eq_obj2id: wp.array
    eq_objtype: wp.array
    eq_solref: wp.array
    eq_solimp: wp.array
    eq_data: wp.array
    eq_active0: wp.array
    eq_connect_adr: wp.array
    eq_wld_adr: wp.array
    eq_jnt_adr: wp.array

    # Actuators
    actuator_trntype: wp.array
    actuator_dyntype: wp.array
    actuator_gaintype: wp.array
    actuator_biastype: wp.array
    actuator_trnid: wp.array
    actuator_ctrllimited: wp.array
    actuator_forcelimited: wp.array
    actuator_ctrlrange: wp.array
    actuator_forcerange: wp.array
    actuator_gainprm: wp.array
    actuator_biasprm: wp.array
    actuator_gear: wp.array
    actuator_lengthrange: wp.array
    actuator_acc0: wp.array
    actuator_ctrladr: wp.array
    actuator_ctrlnum: wp.array
    jnt_names: tuple[str, ...] = ()


@dataclasses.dataclass
class RigidData:
    """Device arrays storing mutable state and step workspaces for ``RigidStep``."""

    nworld: int
    naconmax: int
    naccdmax: int
    njmax: int
    njmax_pad: int
    njmax_nnz: int
    time: wp.array
    qpos: wp.array
    qvel: wp.array
    ctrl: wp.array
    act: wp.array
    act_dot: wp.array
    mocap_pos: wp.array
    mocap_quat: wp.array
    xfrc_applied: wp.array
    qfrc_applied: wp.array
    eq_active: wp.array
    xpos: wp.array
    xquat: wp.array
    xmat: wp.array
    xipos: wp.array
    ximat: wp.array
    xanchor: wp.array
    xaxis: wp.array
    geom_xpos: wp.array
    geom_xmat: wp.array
    site_xpos: wp.array
    site_xmat: wp.array
    subtree_com: wp.array
    cdof: wp.array
    cdof_dot: wp.array
    cinert: wp.array
    crb: wp.array
    cvel: wp.array
    cacc: wp.array
    cfrc_int: wp.array
    M: wp.array
    qLD: wp.array
    qLDiagInv: wp.array
    actuator_length: wp.array
    actuator_moment: wp.array
    actuator_velocity: wp.array
    actuator_force: wp.array
    moment_rownnz: wp.array
    moment_rowadr: wp.array
    moment_colind: wp.array
    qfrc_spring: wp.array
    qfrc_damper: wp.array
    qfrc_gravcomp: wp.array
    qfrc_fluid: wp.array
    qfrc_passive: wp.array
    qfrc_actuator: wp.array
    qfrc_adhesion: wp.array
    qfrc_smooth: wp.array
    qfrc_bias: wp.array
    qfrc_constraint: wp.array
    qacc_smooth: wp.array
    qacc_warmstart: wp.array
    qacc: wp.array
    ncollision: wp.array
    nacon: wp.array
    ne: wp.array
    nf: wp.array
    nl: wp.array
    nefc: wp.array
    solver_niter: wp.array
    overflow: wp.array
    energy: wp.array
    contact: RigidContact
    efc: RigidEfc


def allocate_rigid_data(
    m: RigidModel,
    *,
    nworld: int,
    nconmax: int,
    njmax: int,
    eq_active_init: np.ndarray | None = None,
    device: Any = None,
) -> RigidData:
    """Allocate a fresh ``RigidData`` workspace on ``device`` matching ``m``."""
    naconmax = max(int(nconmax) * int(nworld), 1)
    njmax = int(njmax)
    njmax_pad, nv_pad = padded_sizes(
        m.nv, njmax, is_sparse=m.is_sparse, solver_type=m.opt.solver
    )
    njmax_nnz = max(njmax * max(m.nv, 1), 1)
    qLD_len = m.qLD_block_total + m.nC
    n_efc_addr = (
        max(m.nmaxpyramid, 1)
        if int(m.opt.cone) == int(ConeType.PYRAMIDAL)
        else max(m.nmaxcondim, 1)
    )

    with wp.ScopedDevice(device):
        contact = RigidContact(
            dist=wp.zeros(naconmax, dtype=wp.float32),
            pos=wp.zeros(naconmax, dtype=wp.vec3),
            frame=wp.zeros(naconmax, dtype=wp.mat33),
            includemargin=wp.zeros(naconmax, dtype=wp.float32),
            friction=wp.zeros(naconmax, dtype=vec5),
            solref=wp.zeros(naconmax, dtype=wp.vec2),
            solreffriction=wp.zeros(naconmax, dtype=wp.vec2),
            solimp=wp.zeros(naconmax, dtype=vec5),
            dim=wp.zeros(naconmax, dtype=wp.int32),
            geom=wp.zeros(naconmax, dtype=wp.vec2i),
            efc_address=wp.full((naconmax, n_efc_addr), -1, dtype=wp.int32),
            worldid=wp.zeros(naconmax, dtype=wp.int32),
            type=wp.full(naconmax, int(ContactType.CONSTRAINT), dtype=wp.int32),
            geomcollisionid=wp.zeros(naconmax, dtype=wp.int32),
            adhesion=wp.zeros(naconmax, dtype=wp.float32),
        )
        if m.is_sparse:
            efc_J = wp.zeros((nworld, 1, njmax_nnz), dtype=wp.float32)
            efc_J_colind = wp.zeros((nworld, 1, njmax_nnz), dtype=wp.int32)
        else:
            efc_J = wp.zeros((nworld, njmax_pad, nv_pad), dtype=wp.float32)
            efc_J_colind = wp.zeros((nworld, 1, 0), dtype=wp.int32)

        efc = RigidEfc(
            type=wp.zeros((nworld, njmax), dtype=wp.int32),
            id=wp.zeros((nworld, njmax), dtype=wp.int32),
            J_rownnz=wp.zeros((nworld, njmax), dtype=wp.int32),
            J_rowadr=wp.zeros((nworld, njmax), dtype=wp.int32),
            J_colind=efc_J_colind,
            J=efc_J,
            pos=wp.zeros((nworld, njmax), dtype=wp.float32),
            margin=wp.zeros((nworld, njmax), dtype=wp.float32),
            D=wp.zeros((nworld, njmax), dtype=wp.float32),
            vel=wp.zeros((nworld, njmax), dtype=wp.float32),
            aref=wp.zeros((nworld, njmax), dtype=wp.float32),
            frictionloss=wp.zeros((nworld, njmax), dtype=wp.float32),
            force=wp.zeros((nworld, njmax), dtype=wp.float32),
            state=wp.zeros((nworld, njmax), dtype=wp.int32),
            Ma=wp.zeros((nworld, m.nv), dtype=wp.float32),
            Jqvel=wp.zeros((nworld, njmax), dtype=wp.float32),
            jtdaj_nrow=wp.zeros((nworld, njmax), dtype=wp.int32),
            jtdaj_adr=wp.zeros((nworld, njmax), dtype=wp.int32),
            jtdaj_nblock=wp.zeros(nworld, dtype=wp.int32),
        )

        if eq_active_init is not None:
            eq_active = wp.array(
                np.broadcast_to(
                    np.asarray(eq_active_init, dtype=bool), (nworld, m.neq)
                ).copy(),
                dtype=bool,
            )
        else:
            eq_active = wp.zeros((nworld, m.neq), dtype=bool)

        qpos0_np = m.qpos0.numpy()
        qpos_init = np.broadcast_to(qpos0_np, (nworld, m.nq)).astype(
            np.float32, copy=True
        )

        # World body 0 starts with identity pose/frame; remaining bodies populated by kinematics.
        xquat_np = np.zeros((nworld, m.nbody, 4), dtype=np.float32)
        xquat_np[:, :, 0] = 1.0
        xmat_np = np.broadcast_to(
            np.eye(3, dtype=np.float32), (nworld, m.nbody, 3, 3)
        ).copy()

        return RigidData(
            nworld=nworld,
            naconmax=naconmax,
            naccdmax=naconmax,
            njmax=njmax,
            njmax_pad=njmax_pad,
            njmax_nnz=njmax_nnz,
            time=wp.zeros(nworld, dtype=wp.float32),
            qpos=wp.array(qpos_init, dtype=wp.float32),
            qvel=wp.zeros((nworld, m.nv), dtype=wp.float32),
            ctrl=wp.zeros((nworld, m.nu), dtype=wp.float32),
            act=wp.zeros((nworld, m.na), dtype=wp.float32),
            act_dot=wp.zeros((nworld, m.na), dtype=wp.float32),
            mocap_pos=wp.zeros((nworld, m.nmocap), dtype=wp.vec3),
            mocap_quat=wp.zeros((nworld, m.nmocap), dtype=wp.quat),
            xfrc_applied=wp.zeros((nworld, m.nbody), dtype=wp.spatial_vector),
            qfrc_applied=wp.zeros((nworld, m.nv), dtype=wp.float32),
            eq_active=eq_active,
            xpos=wp.zeros((nworld, m.nbody), dtype=wp.vec3),
            xquat=wp.array(xquat_np, dtype=wp.quat),
            xmat=wp.array(xmat_np, dtype=wp.mat33),
            xipos=wp.zeros((nworld, m.nbody), dtype=wp.vec3),
            ximat=wp.array(xmat_np, dtype=wp.mat33),
            xanchor=wp.zeros((nworld, m.njnt), dtype=wp.vec3),
            xaxis=wp.zeros((nworld, m.njnt), dtype=wp.vec3),
            geom_xpos=wp.zeros((nworld, m.ngeom), dtype=wp.vec3),
            geom_xmat=wp.zeros((nworld, m.ngeom), dtype=wp.mat33),
            site_xpos=wp.zeros((nworld, m.nsite), dtype=wp.vec3),
            site_xmat=wp.zeros((nworld, m.nsite), dtype=wp.mat33),
            subtree_com=wp.zeros((nworld, m.nbody), dtype=wp.vec3),
            cdof=wp.zeros((nworld, m.nv), dtype=wp.spatial_vector),
            cdof_dot=wp.zeros((nworld, m.nv), dtype=wp.spatial_vector),
            cinert=wp.zeros((nworld, m.nbody), dtype=vec10),
            crb=wp.zeros((nworld, m.nbody), dtype=vec10),
            cvel=wp.zeros((nworld, m.nbody), dtype=wp.spatial_vector),
            cacc=wp.zeros((nworld, m.nbody), dtype=wp.spatial_vector),
            cfrc_int=wp.zeros((nworld, m.nbody), dtype=wp.spatial_vector),
            M=wp.zeros((nworld, m.nC), dtype=wp.float32),
            qLD=wp.zeros((nworld, qLD_len), dtype=wp.float32),
            qLDiagInv=wp.zeros((nworld, m.nv), dtype=wp.float32),
            actuator_length=wp.zeros((nworld, m.nu), dtype=wp.float32),
            actuator_moment=wp.zeros((nworld, m.nu), dtype=wp.float32),
            actuator_velocity=wp.zeros((nworld, m.nu), dtype=wp.float32),
            actuator_force=wp.zeros((nworld, m.nu), dtype=wp.float32),
            moment_rownnz=wp.zeros((nworld, m.nu), dtype=wp.int32),
            moment_rowadr=wp.zeros((nworld, m.nu), dtype=wp.int32),
            moment_colind=wp.zeros((nworld, m.nu), dtype=wp.int32),
            qfrc_spring=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_damper=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_gravcomp=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_fluid=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_passive=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_actuator=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_adhesion=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_smooth=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_bias=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qfrc_constraint=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qacc_smooth=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qacc_warmstart=wp.zeros((nworld, m.nv), dtype=wp.float32),
            qacc=wp.zeros((nworld, m.nv), dtype=wp.float32),
            ncollision=wp.zeros(1, dtype=wp.int32),
            nacon=wp.zeros(1, dtype=wp.int32),
            ne=wp.zeros(nworld, dtype=wp.int32),
            nf=wp.zeros(nworld, dtype=wp.int32),
            nl=wp.zeros(nworld, dtype=wp.int32),
            nefc=wp.zeros(nworld, dtype=wp.int32),
            solver_niter=wp.zeros(nworld, dtype=wp.int32),
            overflow=wp.zeros(nworld, dtype=wp.int32),
            energy=wp.zeros(nworld, dtype=wp.vec2),
            contact=contact,
            efc=efc,
        )
