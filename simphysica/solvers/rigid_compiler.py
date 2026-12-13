# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Direct compiler from Newton Model (IO) to local RigidModel / RigidData."""

from __future__ import annotations

import dataclasses
from typing import Any

import newton
import numpy as np
import warp as wp
from newton import (
    BodyFlags,
    GeoType,
    JointTargetMode,
    JointType,
    ModelFlags,
    ShapeFlags,
)

from . import model_conversion, rigid_constants, rigid_kinematics
from .rigid_model import (
    RigidBlockDim,
    RigidCallback,
    RigidData,
    RigidModel,
    RigidOption,
    allocate_rigid_data,
    compute_collision_pairs,
)
from .rigid_topology import build_tree_topology, compile_convex_mesh_hull
from .rigid_types import (
    BiasType,
    BroadphaseFilter,
    ConeType,
    DisableBit,
    DynType,
    EqType,
    GainType,
    GeomType,
    IntegratorType,
    ObjType,
    SolverType,
    TrnType,
    vec5,
    vec6,
    vec10,
    vec12,
)
from .rigid_types import (
    JointType as RigidJointType,
)

KINEMATIC_ARMATURE = 1.0e10
_MAXVAL = 1.0e5
_DEFAULT_SOLREF = np.array([0.02, 1.0], dtype=np.float32)
_DEFAULT_SOLIMP = np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float32)
_DEFAULT_PAIR_FRICTION = np.array([1.0, 1.0, 0.005, 1e-4, 1e-4], dtype=np.float32)

_GEO_TO_GEOM = {
    int(GeoType.PLANE): int(GeomType.PLANE),
    int(GeoType.SPHERE): int(GeomType.SPHERE),
    int(GeoType.CAPSULE): int(GeomType.CAPSULE),
    int(GeoType.ELLIPSOID): int(GeomType.ELLIPSOID),
    int(GeoType.CYLINDER): int(GeomType.CYLINDER),
    int(GeoType.BOX): int(GeomType.BOX),
    int(GeoType.MESH): int(GeomType.MESH),
    int(GeoType.CONVEX_MESH): int(GeomType.MESH),
}


def _quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 0.0:
        q = q / n
    else:
        q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _quat_inv_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_rot_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    w = q[3]
    v = np.asarray(v, dtype=np.float64)
    return (
        2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)
    )


def _xform_inv(tf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(tf[:3], dtype=np.float64)
    q = np.asarray(tf[3:7], dtype=np.float64)
    qi = _quat_inv_xyzw(q)
    return -_quat_rot_xyzw(qi, p), qi


def _xform_mul(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return p1 + _quat_rot_xyzw(q1, p2), _quat_mul_xyzw(q1, q2)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _principal_inertia(inertia_3x3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return descending principal moments and right-handed wxyz quaternion."""
    mat = 0.5 * (
        np.asarray(inertia_3x3, dtype=np.float64)
        + np.asarray(inertia_3x3, dtype=np.float64).T
    )
    vals, vecs = np.linalg.eigh(mat)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    frame = vecs[:, order].copy()
    if np.linalg.det(frame) < 0.0:
        frame[:, 2] = -frame[:, 2]
    return vals.astype(np.float32), _rotmat_to_quat_wxyz(frame).astype(np.float32)


def _geom_size_from_shape(gtype: int, raw_scale: np.ndarray) -> np.ndarray:
    s = np.asarray(raw_scale, dtype=np.float32)
    if gtype == int(GeomType.PLANE):
        return np.array([s[0], s[1], 0.0], dtype=np.float32)
    if gtype == int(GeomType.SPHERE):
        return np.array([s[0], 0.0, 0.0], dtype=np.float32)
    if gtype in (int(GeomType.CAPSULE), int(GeomType.CYLINDER)):
        return np.array([s[0], s[1], 0.0], dtype=np.float32)
    if gtype in (int(GeomType.BOX), int(GeomType.ELLIPSOID)):
        return np.array([s[0], s[1], s[2]], dtype=np.float32)
    if np.any(s > 0.0):
        out = s.copy()
        out[out == 0.0] = out[out > 0.0][0]
        return out
    return np.ones(3, dtype=np.float32)


def _convert_solref(ke: float, kd: float) -> tuple[float, float]:
    if ke > 0.0 and kd > 0.0:
        return (float(2.0 / kd), float(0.5 * kd * np.sqrt(1.0 / ke)))
    return (float(_DEFAULT_SOLREF[0]), float(_DEFAULT_SOLREF[1]))


def _parse_solver(value: Any) -> int:
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "newton":
            return int(SolverType.NEWTON)
        if v == "cg":
            return int(SolverType.CG)
        raise ValueError(f"Unsupported rigid solver: {value!r}")
    return int(value)


def _parse_integrator(value: Any) -> int:
    if isinstance(value, str):
        v = value.strip().lower()
        mapping = {
            "euler": IntegratorType.EULER,
            "rk4": IntegratorType.RK4,
            "implicit": IntegratorType.IMPLICIT,
            "implicitfast": IntegratorType.IMPLICITFAST,
            "discrete": IntegratorType.DISCRETE,
        }
        if v not in mapping:
            raise ValueError(f"Unsupported integrator: {value!r}")
        return int(mapping[v])
    return int(value)


def _parse_cone(value: Any) -> int:
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "pyramidal":
            return int(ConeType.PYRAMIDAL)
        if v == "elliptic":
            return int(ConeType.ELLIPTIC)
        raise ValueError(f"Unsupported friction cone: {value!r}")
    return int(value)


def _topological_sort_dfs(
    joints: np.ndarray, parents: np.ndarray, children: np.ndarray
) -> np.ndarray:
    """Depth-first topological ordering of joints matching tree traversal order."""
    if len(joints) == 0:
        return np.empty(0, dtype=np.int32)
    by_parent: dict[int, list[int]] = {}
    joint_set = [int(j) for j in joints]
    child_bodies = {int(children[j]) for j in joint_set}
    for j in joint_set:
        by_parent.setdefault(int(parents[j]), []).append(j)
    roots = [j for j in joint_set if int(parents[j]) not in child_bodies]
    ordered: list[int] = []
    visited: set[int] = set()

    def dfs(j: int) -> None:
        if j in visited:
            return
        visited.add(j)
        ordered.append(j)
        for nxt in by_parent.get(int(children[j]), ()):
            dfs(nxt)

    for r in roots:
        dfs(r)
    for j in joint_set:
        dfs(j)
    return np.asarray(ordered, dtype=np.int32)


def _greedy_color_graph(num_nodes: int, edges: np.ndarray) -> np.ndarray:
    """Welsh-Powell greedy graph coloring returning 1-based colors per node."""
    colors = np.zeros(num_nodes, dtype=np.int32)
    if num_nodes == 0:
        return colors
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for a, b in edges:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    order = sorted(range(num_nodes), key=lambda u: len(adj[u]), reverse=True)
    for u in order:
        used = {int(colors[v]) for v in adj[u] if colors[v] > 0}
        c = 1
        while c in used:
            c += 1
        colors[u] = c
    return colors


def _find_body_collision_filter_pairs(
    model: newton.Model,
    selected_bodies: np.ndarray,
    colliding_shapes: np.ndarray,
) -> list[tuple[int, int]]:
    """Return body pairs whose every colliding shape pair is filtered out.

    Bodies with no colliding shapes are excluded from this check so a shape-free
    carrier body cannot suppress collisions of its welded children.
    """
    shape_set = set(map(int, colliding_shapes))
    active_bodies = [
        int(b)
        for b in selected_bodies
        if shape_set.intersection(model.body_shapes.get(int(b), ()))
    ]
    if len(active_bodies) < 2:
        return []
    body_shapes = {
        b: [s for s in model.body_shapes[b] if s in shape_set] for b in active_bodies
    }
    ba, bb = np.triu_indices(len(active_bodies), k=1)
    candidate_pairs: list[tuple[int, int]] = []
    pair_counts = np.empty(len(ba), dtype=np.int64)
    for k, (ia, ib) in enumerate(zip(ba, bb)):
        s1 = body_shapes[active_bodies[int(ia)]]
        s2 = body_shapes[active_bodies[int(ib)]]
        pair_counts[k] = len(s1) * len(s2)
        candidate_pairs.extend((a, b) for a in s1 for b in s2)
    if not candidate_pairs:
        return []
    filtered = model.shape_collision_filter_mask(
        np.asarray(candidate_pairs, dtype=np.int64).reshape((-1, 2))
    )
    unfiltered_cum = np.concatenate(([0], np.cumsum(~filtered)))
    seg_ends = np.cumsum(pair_counts)
    excluded = unfiltered_cum[seg_ends] == unfiltered_cum[seg_ends - pair_counts]
    return [
        (active_bodies[int(ba[k])], active_bodies[int(bb[k])])
        for k in np.flatnonzero(excluded)
    ]


def _color_collision_shapes(
    model: newton.Model, colliding_shapes: np.ndarray
) -> np.ndarray:
    """Assign 1-based collision colors so colliding pairs get distinct colors."""
    shape_color = np.zeros(model.shape_count, dtype=np.int32)
    num_shapes = len(colliding_shapes)
    if num_shapes < 2:
        if num_shapes == 1:
            shape_color[int(colliding_shapes[0])] = 1
        return shape_color
    sa, sb = np.triu_indices(num_shapes, k=1)
    cgroup = model.shape_collision_group.numpy()[colliding_shapes]
    pairs = np.stack((colliding_shapes[sa], colliding_shapes[sb]), axis=1)
    filtered = model.shape_collision_filter_mask(pairs)
    ga, gb = cgroup[sa], cgroup[sb]
    edge_mask = ~filtered & ((ga == gb) | (ga == -1) | (gb == -1))
    edges = np.stack((sa[edge_mask], sb[edge_mask]), axis=1).astype(np.int32)
    if len(edges) > 0:
        colors = _greedy_color_graph(num_shapes, edges)
        shape_color[colliding_shapes] = colors
    else:
        shape_color[colliding_shapes] = 1
    return shape_color


def _vertices_are_planar(vertices: np.ndarray, extent: np.ndarray) -> bool:
    if len(vertices) < 4:
        return True
    max_extent = float(extent.max())
    if max_extent <= 1e-12:
        return True
    centered = vertices - vertices.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return float(s[-1]) <= 1e-6 * max_extent


@dataclasses.dataclass
class CompiledRigidModel:
    """Bundle of compiled RigidModel/RigidData and Newton<->Rigid index maps."""

    newton_model: newton.Model
    rigid_model: RigidModel
    rigid_data: RigidData
    rigid_body_to_model: wp.array
    rigid_geom_to_shape: wp.array
    shape_to_rigid_geom: wp.array
    rigid_jnt_to_dof: wp.array
    rigid_dof_to_model_dof: wp.array
    newton_dof_to_body: wp.array
    rigid_q_start: wp.array
    rigid_qd_start: wp.array
    body_free_qd_start: wp.array
    rigid_actuator_ctrl_source: wp.array | None
    rigid_actuator_to_model_idx: wp.array | None
    rigid_actuator_to_model_target_q_idx: wp.array | None
    rigid_actuator_to_target_q_axis_idx: wp.array | None
    rigid_actuator_to_model_ball_jnt: wp.array | None
    rigid_eq_to_model_eq: wp.array
    rigid_eq_to_model_mimic: wp.array
    rigid_pair_to_model_pair: wp.array
    rigid_body_is_kinematic: wp.array
    axis_to_actuator: np.ndarray
    total_loop_joint_coords: int
    total_loop_joint_dofs: int
    use_native_contacts: bool
    zero_margins_for_native_ccd: bool
    nworld: int
    bodies_per_world: int
    shapes_per_world: int
    first_env_shape_base: int
    raw_solreflimit_validated: bool = False


def compile_newton_model(
    model: newton.Model,
    *,
    state: newton.State | None = None,
    separate_worlds: bool | None = None,
    use_native_contacts: bool = True,
    enable_multiccd: bool = False,
    disable_contacts: bool = False,
    solver: str | int = "newton",
    integrator: str | int = "implicitfast",
    cone: str | int = "elliptic",
    iterations: int = 100,
    ls_iterations: int = 50,
    impratio: float = 1.0,
    tolerance: float = 1.0e-6,
    ls_tolerance: float = 0.01,
    noslip_iterations: int = 0,
    noslip_tolerance: float = 1.0e-6,
    nconmax: int | None = None,
    njmax: int | None = None,
    skip_visual_only_geoms: bool = True,
) -> CompiledRigidModel:
    """Compile a ``newton.Model`` directly into local ``RigidModel`` and ``RigidData``."""
    device = model.device
    if separate_worlds is None:
        separate_worlds = model.world_count > 1
    nworld = model.world_count if separate_worlds else 1

    solver_int = _parse_solver(solver)
    integrator_int = _parse_integrator(integrator)
    cone_int = _parse_cone(cone)

    disableflags = 0
    if not enable_multiccd:
        disableflags |= int(DisableBit.MULTICCD)
    if disable_contacts:
        disableflags |= int(DisableBit.CONTACT)
    enableflags = 0
    zero_margins_for_native_ccd = use_native_contacts and (
        enable_multiccd or not (disableflags & int(DisableBit.NATIVECCD))
    )

    # Read Newton model IO arrays on host.
    body_world = model.body_world.numpy()
    body_mass = model.body_mass.numpy()
    body_com = model.body_com.numpy()
    body_inertia = model.body_inertia.numpy()
    body_flags = model.body_flags.numpy()
    body_q = (
        state.body_q.numpy()
        if state is not None and state.body_q is not None
        else model.body_q.numpy()
    )

    joint_world = model.joint_world.numpy()
    joint_type = model.joint_type.numpy()
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    joint_articulation = model.joint_articulation.numpy()
    joint_X_p = model.joint_X_p.numpy()
    joint_X_c = model.joint_X_c.numpy()
    joint_axis = model.joint_axis.numpy()
    joint_dof_dim = model.joint_dof_dim.numpy()
    joint_q_start = model.joint_q_start.numpy()
    joint_qd_start = model.joint_qd_start.numpy()
    joint_target_q_start = (
        model.joint_target_q_start.numpy()
        if hasattr(model, "joint_target_q_start")
        and model.joint_target_q_start is not None
        else joint_q_start
    )
    joint_armature = model.joint_armature.numpy()
    joint_friction = model.joint_friction.numpy()
    joint_limit_lower = model.joint_limit_lower.numpy()
    joint_limit_upper = model.joint_limit_upper.numpy()
    joint_effort_limit = model.joint_effort_limit.numpy()
    joint_target_ke = model.joint_target_ke.numpy()
    joint_target_kd = model.joint_target_kd.numpy()
    joint_target_mode = model.joint_target_mode.numpy()
    joint_stiffness = (
        model.joint_stiffness.numpy()
        if getattr(model, "joint_stiffness", None) is not None
        else None
    )
    joint_damping = (
        model.joint_damping.numpy()
        if getattr(model, "joint_damping", None) is not None
        else None
    )
    joint_limit_margin = (
        model.joint_limit_margin.numpy()
        if getattr(model, "joint_limit_margin", None) is not None
        else None
    )

    shape_world = model.shape_world.numpy()
    shape_type = model.shape_type.numpy()
    shape_flags = model.shape_flags.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_transform = model.shape_transform.numpy()
    shape_collision_group = model.shape_collision_group.numpy()
    shape_mu = model.shape_material_mu.numpy()
    shape_mu_torsional = (
        model.shape_material_mu_torsional.numpy()
        if getattr(model, "shape_material_mu_torsional", None) is not None
        else np.full(model.shape_count, 0.005, dtype=np.float32)
    )
    shape_mu_rolling = (
        model.shape_material_mu_rolling.numpy()
        if getattr(model, "shape_material_mu_rolling", None) is not None
        else np.full(model.shape_count, 0.0001, dtype=np.float32)
    )
    shape_ke = model.shape_material_ke.numpy()
    shape_kd = model.shape_material_kd.numpy()
    shape_margin = model.shape_margin.numpy()
    shape_gap = model.shape_gap.numpy()

    custom = getattr(model, "rigid", None)

    def get_attr(name: str) -> np.ndarray | None:
        if custom is None:
            return None
        val = getattr(custom, name, None)
        if val is None:
            return None
        return val.numpy() if hasattr(val, "numpy") else np.asarray(val)

    body_gravcomp_attr = get_attr("gravcomp")
    shape_condim_attr = get_attr("condim")
    shape_priority_attr = get_attr("geom_priority")
    shape_solimp_attr = get_attr("geom_solimp")
    shape_solmix_attr = get_attr("geom_solmix")
    shape_solref_attr = get_attr("solref")
    shape_solref_mode_attr = get_attr("solref_mode")
    jnt_solref_limit_attr = get_attr("solreflimit")
    jnt_solref_limit_mode_attr = get_attr("solreflimit_mode")
    jnt_solimp_limit_attr = get_attr("solimplimit")
    dof_solref_attr = get_attr("solreffriction")
    dof_solimp_attr = get_attr("solimpfriction")
    jnt_actgravcomp_attr = get_attr("jnt_actgravcomp")

    eq_type_attr = get_attr("equality_constraint_type")
    eq_objtype_attr = get_attr("equality_constraint_objtype")
    eq_body1_attr = get_attr("equality_constraint_body1")
    eq_body2_attr = get_attr("equality_constraint_body2")
    eq_joint1_attr = get_attr("equality_constraint_joint1")
    eq_joint2_attr = get_attr("equality_constraint_joint2")
    eq_anchor_attr = get_attr("equality_constraint_anchor")
    eq_relpose_attr = get_attr("equality_constraint_relpose")
    eq_polycoef_attr = get_attr("equality_constraint_polycoef")
    eq_torquescale_attr = get_attr("equality_constraint_torquescale")
    eq_enabled_attr = get_attr("equality_constraint_enabled")
    eq_world_attr = get_attr("equality_constraint_world")
    eq_solref_attr = get_attr("eq_solref")
    eq_solimp_attr = get_attr("eq_solimp")
    eq_count = (
        int(len(eq_type_attr))
        if eq_type_attr is not None
        else int(model.custom_frequency_counts.get("rigid:equality_constraint", 0))
    )

    mimic_count = int(getattr(model, "constraint_mimic_count", 0) or 0)
    mimic_j0 = (
        model.constraint_mimic_joint0.numpy()
        if mimic_count > 0
        else np.empty(0, np.int32)
    )
    mimic_j1 = (
        model.constraint_mimic_joint1.numpy()
        if mimic_count > 0
        else np.empty(0, np.int32)
    )
    mimic_c0 = (
        model.constraint_mimic_coef0.numpy()
        if mimic_count > 0
        else np.empty(0, np.float32)
    )
    mimic_c1 = (
        model.constraint_mimic_coef1.numpy()
        if mimic_count > 0
        else np.empty(0, np.float32)
    )
    mimic_enabled = (
        model.constraint_mimic_enabled.numpy() if mimic_count > 0 else np.empty(0, bool)
    )
    mimic_world = (
        model.constraint_mimic_world.numpy()
        if mimic_count > 0
        else np.empty(0, np.int32)
    )

    # Select template world entities.
    if separate_worlds:
        non_neg = body_world[body_world >= 0]
        first_world = int(non_neg.min()) if len(non_neg) > 0 else 0
        selected_shapes = np.where((shape_world == first_world) | (shape_world < 0))[
            0
        ].astype(np.int32)
        selected_bodies = np.where((body_world == first_world) | (body_world < 0))[
            0
        ].astype(np.int32)
        selected_joints = np.where((joint_world == first_world) | (joint_world < 0))[
            0
        ].astype(np.int32)
        selected_constraints = (
            np.where((eq_world_attr == first_world) | (eq_world_attr < 0))[0].astype(
                np.int32
            )
            if eq_world_attr is not None and eq_count > 0
            else np.empty(0, dtype=np.int32)
        )
        selected_mimics = (
            np.where((mimic_world == first_world) | (mimic_world < 0))[0].astype(
                np.int32
            )
            if mimic_count > 0
            else np.empty(0, dtype=np.int32)
        )
    else:
        first_world = 0
        selected_shapes = np.arange(model.shape_count, dtype=np.int32)
        selected_bodies = np.arange(model.body_count, dtype=np.int32)
        selected_joints = np.arange(model.joint_count, dtype=np.int32)
        selected_constraints = np.arange(eq_count, dtype=np.int32)
        selected_mimics = np.arange(mimic_count, dtype=np.int32)

    first_env_shapes = np.where(shape_world == first_world)[0]
    selected_shapes_set = set(map(int, selected_shapes))

    # Partition joints: static roots, articulated DFS tree, dynamic standalone roots, loop joints.
    joints_unassigned = selected_joints[joint_articulation[selected_joints] == -1]
    joints_articulated = selected_joints[joint_articulation[selected_joints] >= 0]
    articulated_bodies = {int(b) for b in joint_child[joints_articulated]}
    articulated_bodies.update(
        int(b) for b in joint_parent[joints_articulated] if int(b) >= 0
    )

    joints_static_roots_list: list[int] = []
    joints_dynamic_roots_list: list[int] = []
    standalone_root_bodies: set[int] = set()
    for j in joints_unassigned:
        child = int(joint_child[j])
        if (
            int(joint_parent[j]) == -1
            and child not in articulated_bodies
            and child not in standalone_root_bodies
        ):
            if int(joint_type[j]) == int(JointType.FIXED):
                joints_static_roots_list.append(int(j))
            else:
                joints_dynamic_roots_list.append(int(j))
            standalone_root_bodies.add(child)

    joints_static_roots = np.asarray(joints_static_roots_list, dtype=np.int32)
    joints_dynamic_roots = np.asarray(joints_dynamic_roots_list, dtype=np.int32)
    standalone_root_set = set(joints_static_roots_list) | set(joints_dynamic_roots_list)
    joints_loop = np.asarray(
        [int(j) for j in joints_unassigned if int(j) not in standalone_root_set],
        dtype=np.int32,
    )
    joint_order = _topological_sort_dfs(joints_articulated, joint_parent, joint_child)

    loop_coord_count = sum(
        int(joint_q_start[j + 1]) - int(joint_q_start[j]) for j in joints_loop
    )
    loop_dof_count = sum(
        int(joint_qd_start[j + 1]) - int(joint_qd_start[j]) for j in joints_loop
    )
    total_loop_joint_coords = loop_coord_count * (
        model.world_count if separate_worlds else 1
    )
    total_loop_joint_dofs = loop_dof_count * (
        model.world_count if separate_worlds else 1
    )

    # Collision coloring and body filter pairs on colliding shapes.
    colliding_shapes = selected_shapes[
        (shape_flags[selected_shapes] & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    ]
    body_filters = _find_body_collision_filter_pairs(
        model, selected_bodies, colliding_shapes
    )
    shape_color = _color_collision_shapes(model, colliding_shapes)
    collision_mask_everything = (1 << 31) - 1

    # Explicit contact-pair shapes (for planar mesh check).
    pair_count_total = int(model.custom_frequency_counts.get("rigid:pair", 0))
    pair_world_attr = get_attr("pair_world")
    pair_geom1_attr = get_attr("pair_geom1")
    pair_geom2_attr = get_attr("pair_geom2")
    pair_contact_shapes: set[int] = set()
    if (
        pair_count_total > 0
        and pair_world_attr is not None
        and pair_geom1_attr is not None
        and pair_geom2_attr is not None
    ):
        for pi in range(min(pair_count_total, len(pair_world_attr))):
            pw = int(pair_world_attr[pi])
            if pw != first_world and pw >= 0:
                continue
            for ps in (int(pair_geom1_attr[pi]), int(pair_geom2_attr[pi])):
                if ps >= 0 and ps in selected_shapes_set:
                    pair_contact_shapes.add(ps)

    # Accumulators for template world entities (world body 0 is index 0).
    body_mapping: dict[int, int] = {-1: 0}
    b_parent: list[int] = [0]
    b_pos: list[np.ndarray] = [np.zeros(3, dtype=np.float32)]
    b_quat: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]
    b_ipos: list[np.ndarray] = [np.zeros(3, dtype=np.float32)]
    b_iquat: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]
    b_mass: list[float] = [0.0]
    b_inertia: list[np.ndarray] = [np.zeros(3, dtype=np.float32)]
    b_gravcomp: list[float] = [0.0]
    b_mocapid: list[int] = [-1]
    b_jntadr: list[int] = [-1]
    b_jntnum: list[int] = [0]
    b_dofadr: list[int] = [-1]
    b_dofnum: list[int] = [0]
    b_geomadr: list[int] = [0]
    b_geomnum: list[int] = [0]
    b_kinematic: list[bool] = [False]
    mocap_count = 0

    j_type_list: list[int] = []
    j_qposadr_list: list[int] = []
    j_dofadr_list: list[int] = []
    j_bodyid_list: list[int] = []
    j_limited_list: list[int] = []
    j_actfrclimited_list: list[bool] = []
    j_actgravcomp_list: list[int] = []
    j_solref_list: list[np.ndarray] = []
    j_solimp_list: list[np.ndarray] = []
    j_pos_list: list[np.ndarray] = []
    j_axis_list: list[np.ndarray] = []
    j_stiffness_list: list[float] = []
    j_range_list: list[np.ndarray] = []
    j_actfrcrange_list: list[np.ndarray] = []
    j_margin_list: list[float] = []
    j_names_list: list[str] = []
    j_to_newton_dof_list: list[int] = []

    qpos0_list: list[float] = []
    qpos_spring_list: list[float] = []

    d_bodyid_list: list[int] = []
    d_jntid_list: list[int] = []
    d_parentid_list: list[int] = []
    d_armature_list: list[float] = []
    d_damping_list: list[float] = []
    d_frictionloss_list: list[float] = []
    d_solref_list: list[np.ndarray] = []
    d_solimp_list: list[np.ndarray] = []
    d_to_newton_dof_list: list[int] = []

    g_type_list: list[int] = []
    g_bodyid_list: list[int] = []
    g_dataid_list: list[int] = []
    g_contype_list: list[int] = []
    g_conaffinity_list: list[int] = []
    g_condim_list: list[int] = []
    g_priority_list: list[int] = []
    g_solmix_list: list[float] = []
    g_solref_list: list[np.ndarray] = []
    g_solimp_list: list[np.ndarray] = []
    g_size_list: list[np.ndarray] = []
    g_aabb_list: list[np.ndarray] = []
    g_rbound_list: list[float] = []
    g_pos_list: list[np.ndarray] = []
    g_quat_list: list[np.ndarray] = []
    g_friction_list: list[np.ndarray] = []
    g_margin_list: list[float] = []
    g_gap_list: list[float] = []

    shape_to_geom: dict[int, int] = {}
    geom_to_shape: dict[int, int] = {}

    mesh_cache: dict[tuple[int, tuple[float, float, float]], int] = {}
    mesh_vertadr_list: list[int] = []
    mesh_vertnum_list: list[int] = []
    mesh_vert_chunks: list[np.ndarray] = []
    mesh_graphadr_list: list[int] = []
    mesh_graph_chunks: list[np.ndarray] = []
    mesh_polynum_list: list[int] = []
    mesh_polyadr_list: list[int] = []
    mesh_polynormal_chunks: list[np.ndarray] = []
    mesh_polyvertadr_chunks: list[np.ndarray] = []
    mesh_polyvertnum_chunks: list[np.ndarray] = []
    mesh_polyvert_chunks: list[np.ndarray] = []
    mesh_polymapadr_chunks: list[np.ndarray] = []
    mesh_polymapnum_chunks: list[np.ndarray] = []
    mesh_polymap_chunks: list[np.ndarray] = []
    mesh_aabb_list: list[np.ndarray] = []
    mesh_rbound_list: list[float] = []
    mesh_center_list: list[np.ndarray] = []
    mesh_vert_total = 0
    mesh_graph_total = 0
    mesh_poly_total = 0
    mesh_polyvert_total = 0
    mesh_polymap_total = 0

    act_trntype_list: list[int] = []
    act_dyntype_list: list[int] = []
    act_gaintype_list: list[int] = []
    act_biastype_list: list[int] = []
    act_trnid_list: list[tuple[int, int]] = []
    act_ctrllimited_list: list[bool] = []
    act_forcelimited_list: list[bool] = []
    act_ctrlrange_list: list[tuple[float, float]] = []
    act_forcerange_list: list[tuple[float, float]] = []
    act_gainprm_list: list[np.ndarray] = []
    act_biasprm_list: list[np.ndarray] = []
    act_gear_list: list[np.ndarray] = []

    act_ctrl_source_list: list[int] = []
    act_to_newton_idx_list: list[int] = []
    act_to_target_q_idx_list: list[int] = []
    act_to_target_q_axis_idx_list: list[int] = []
    act_to_ball_jnt_list: list[int] = []

    dofs_per_world = model.joint_dof_count // max(model.world_count, 1)
    axis_to_actuator = np.full((model.joint_dof_count, 2), -1, dtype=np.int32)
    joint_rigid_dof_start: dict[int, int] = {}
    joint_rigid_qpos_start: dict[int, int] = {}
    model_joint_to_rigid_joint: dict[int, int] = {}

    def add_geoms_for_body(newton_body_id: int) -> None:
        rigid_body = body_mapping[newton_body_id]
        start_g = len(g_type_list)
        shapes = model.body_shapes.get(newton_body_id)
        if shapes:
            for shape in shapes:
                s = int(shape)
                if s not in selected_shapes_set:
                    continue
                sflags = int(shape_flags[s])
                if sflags & int(ShapeFlags.SITE):
                    continue
                if skip_visual_only_geoms and not (
                    sflags & int(ShapeFlags.COLLIDE_SHAPES)
                ):
                    continue
                stype = int(shape_type[s])
                if stype == int(GeoType.PLANE) and newton_body_id != -1:
                    raise ValueError("Planes can only be attached to static bodies")
                if stype not in _GEO_TO_GEOM:
                    raise NotImplementedError(
                        f"Unsupported shape type {GeoType(stype).name} in rigid compiler"
                    )
                gtype = _GEO_TO_GEOM[stype]
                tf = shape_transform[s]
                pos = np.asarray(tf[:3], dtype=np.float32)
                quat = _quat_xyzw_to_wxyz(tf[3:7]).astype(np.float32)
                raw_size = np.asarray(shape_scale[s], dtype=np.float64).copy()
                dataid = -1
                aabb = np.zeros((2, 3), dtype=np.float32)
                rbound = 0.0

                if stype in (int(GeoType.MESH), int(GeoType.CONVEX_MESH)):
                    mesh_src = model.shape_source[s]
                    scale_key = tuple(round(float(x), 8) for x in raw_size)
                    key = (id(mesh_src), scale_key)
                    if key not in mesh_cache:
                        verts = (
                            np.asarray(mesh_src.vertices, dtype=np.float64) * raw_size
                        )
                        extent = verts.max(axis=0) - verts.min(axis=0)
                        is_planar = _vertices_are_planar(verts, extent)
                        uses_contact = (
                            bool(sflags & int(ShapeFlags.COLLIDE_SHAPES))
                            and int(shape_collision_group[s]) != 0
                        ) or (s in pair_contact_shapes)
                        if (
                            is_planar
                            and use_native_contacts
                            and not disable_contacts
                            and uses_contact
                        ):
                            raise ValueError(
                                f"Planar mesh collider not supported for rigid contact generation: shape {s}"
                            )
                        if is_planar:
                            eps = max(float(extent.max()) * 1e-4, 1e-5)
                            axis_min = int(np.argmin(extent))
                            extra = verts[0].copy()
                            extra[axis_min] += eps
                            verts = np.vstack([verts, extra])
                        nonlocal mesh_vert_total, mesh_graph_total, mesh_poly_total
                        nonlocal mesh_polyvert_total, mesh_polymap_total
                        # The collision kernels take a geom's origin for a point
                        # inside its hull: plane-mesh keeps the face vertices below
                        # it and GJK starts from the difference of two origins. A
                        # mesh may be authored about any point (a base face, the
                        # body origin), so its hull is stored about the mean of its
                        # vertices and the geom carries the offset.
                        center = verts.mean(axis=0)
                        hull = compile_convex_mesh_hull(verts - center)
                        mid = len(mesh_vertadr_list)
                        mesh_cache[key] = mid
                        nv_m = len(hull["vert"])
                        mesh_vertadr_list.append(mesh_vert_total)
                        mesh_vertnum_list.append(nv_m)
                        mesh_vert_chunks.append(hull["vert"])
                        mesh_vert_total += nv_m

                        if hull["has_graph"]:
                            mesh_graphadr_list.append(mesh_graph_total)
                            mesh_graph_chunks.append(hull["graph"])
                            mesh_graph_total += len(hull["graph"])
                        else:
                            mesh_graphadr_list.append(-1)

                        np_m = len(hull["polynormal"])
                        mesh_polyadr_list.append(mesh_poly_total)
                        mesh_polynum_list.append(np_m)
                        mesh_polynormal_chunks.append(hull["polynormal"])
                        mesh_polyvertadr_chunks.append(
                            hull["polyvertadr"] + mesh_polyvert_total
                        )
                        mesh_polyvertnum_chunks.append(hull["polyvertnum"])
                        mesh_polyvert_chunks.append(hull["polyvert"])
                        mesh_polymapadr_chunks.append(
                            hull["polymapadr"] + mesh_polymap_total
                        )
                        mesh_polymapnum_chunks.append(hull["polymapnum"])
                        mesh_polymap_chunks.append(hull["polymap"])
                        mesh_poly_total += np_m
                        mesh_polyvert_total += len(hull["polyvert"])
                        mesh_polymap_total += len(hull["polymap"])
                        mesh_aabb_list.append(
                            np.stack([hull["aabb_center"], hull["aabb_half"]], axis=0)
                        )
                        mesh_rbound_list.append(hull["rbound"])
                        mesh_center_list.append(center)

                    dataid = mesh_cache[key]
                    aabb = mesh_aabb_list[dataid]
                    rbound = mesh_rbound_list[dataid]
                    pos = (
                        pos
                        + _quat_rot_xyzw(
                            np.asarray(tf[3:7], dtype=np.float64),
                            mesh_center_list[dataid],
                        )
                    ).astype(np.float32)

                size = _geom_size_from_shape(gtype, raw_size)

                if (
                    not (sflags & int(ShapeFlags.COLLIDE_SHAPES))
                    or int(shape_collision_group[s]) == 0
                ):
                    contype, conaffinity = 0, 0
                else:
                    color = int(shape_color[s])
                    if color < 31:
                        contype = 1 << color
                        conaffinity = collision_mask_everything & ~contype
                    else:
                        contype, conaffinity = 1, collision_mask_everything

                solref_mode = (
                    int(shape_solref_mode_attr[s])
                    if shape_solref_mode_attr is not None
                    else 2
                )
                if solref_mode == 1 and shape_solref_attr is not None:
                    solref = np.asarray(shape_solref_attr[s], dtype=np.float32)
                else:
                    solref = np.asarray(
                        _convert_solref(float(shape_ke[s]), float(shape_kd[s])),
                        dtype=np.float32,
                    )

                solimp = (
                    np.asarray(shape_solimp_attr[s], dtype=np.float32)
                    if shape_solimp_attr is not None
                    else _DEFAULT_SOLIMP.copy()
                )
                condim = (
                    int(shape_condim_attr[s]) if shape_condim_attr is not None else 3
                )
                priority = (
                    int(shape_priority_attr[s])
                    if shape_priority_attr is not None
                    else 0
                )
                solmix = (
                    float(shape_solmix_attr[s])
                    if shape_solmix_attr is not None
                    else 1.0
                )
                margin = 0.0 if zero_margins_for_native_ccd else float(shape_margin[s])
                gap = float(shape_gap[s])
                friction = np.array(
                    [
                        float(shape_mu[s]),
                        float(shape_mu_torsional[s]),
                        float(shape_mu_rolling[s]),
                    ],
                    dtype=np.float32,
                )

                gid = len(g_type_list)
                g_type_list.append(gtype)
                g_bodyid_list.append(rigid_body)
                g_dataid_list.append(dataid)
                g_contype_list.append(contype)
                g_conaffinity_list.append(conaffinity)
                g_condim_list.append(condim)
                g_priority_list.append(priority)
                g_solmix_list.append(solmix)
                g_solref_list.append(solref)
                g_solimp_list.append(solimp)
                g_size_list.append(size)
                g_aabb_list.append(aabb)
                g_rbound_list.append(rbound)
                g_pos_list.append(pos)
                g_quat_list.append(quat)
                g_friction_list.append(friction)
                g_margin_list.append(margin)
                g_gap_list.append(gap)
                shape_to_geom[s] = gid
                geom_to_shape[gid] = s

        b_geomadr[rigid_body] = start_g
        b_geomnum[rigid_body] = len(g_type_list) - start_g

    # Worldbody geoms first.
    add_geoms_for_body(-1)

    def add_body_for_joint(
        j: int, *, mocap: bool | None
    ) -> tuple[int, int, int, bool, int, np.ndarray]:
        nonlocal mocap_count
        parent = int(joint_parent[j])
        child = int(joint_child[j])
        child_kin = bool(int(body_flags[child]) & int(BodyFlags.KINEMATIC))
        if mocap is None:
            mocap = child_kin
        rigid_id = len(b_parent)
        body_mapping[child] = rigid_id
        jtype = int(joint_type[j])
        cx = joint_X_c[j]
        if jtype == int(JointType.FREE):
            pos = np.asarray(body_q[child, :3], dtype=np.float32)
            quat = _quat_xyzw_to_wxyz(body_q[child, 3:7]).astype(np.float32)
        else:
            inv_p, inv_q = _xform_inv(cx)
            p_res, q_res = _xform_mul(
                np.asarray(joint_X_p[j, :3], dtype=np.float64),
                np.asarray(joint_X_p[j, 3:7], dtype=np.float64),
                inv_p,
                inv_q,
            )
            pos = p_res.astype(np.float32)
            quat = _quat_xyzw_to_wxyz(q_res).astype(np.float32)

        mass = float(body_mass[child])
        if mass > 0.0:
            ipos = np.asarray(body_com[child], dtype=np.float32)
            inertia_diag, iquat = _principal_inertia(body_inertia[child])
        else:
            ipos = np.zeros(3, dtype=np.float32)
            inertia_diag = np.zeros(3, dtype=np.float32)
            iquat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        gc = float(body_gravcomp_attr[child]) if body_gravcomp_attr is not None else 0.0
        mid = mocap_count if mocap else -1
        if mocap:
            mocap_count += 1

        b_parent.append(body_mapping[parent])
        b_pos.append(pos)
        b_quat.append(quat)
        b_ipos.append(ipos)
        b_iquat.append(iquat)
        b_mass.append(mass)
        b_inertia.append(inertia_diag)
        b_gravcomp.append(gc)
        b_mocapid.append(mid)
        b_jntadr.append(-1)
        b_jntnum.append(0)
        b_dofadr.append(-1)
        b_dofnum.append(0)
        b_geomadr.append(0)
        b_geomnum.append(0)
        b_kinematic.append(child_kin)
        return rigid_id, parent, child, child_kin, jtype, cx

    # Static world roots.
    for j in joints_static_roots:
        _, _, child, _, _, _ = add_body_for_joint(int(j), mocap=None)
        add_geoms_for_body(child)

    def last_ancestor_dof(rigid_body: int) -> int:
        cur = b_parent[rigid_body]
        while cur > 0:
            if b_dofnum[cur] > 0:
                return b_dofadr[cur] + b_dofnum[cur] - 1
            cur = b_parent[cur]
        return -1

    def add_joint_actuator(
        rigid_jnt: int,
        ai: int,
        tq: int,
        gainprm: list[float],
        biasprm: list[float],
        is_position: bool,
    ) -> int:
        aid = len(act_trntype_list)
        act_trntype_list.append(int(TrnType.JOINT))
        act_dyntype_list.append(int(DynType.NONE))
        act_gaintype_list.append(int(GainType.FIXED))
        act_biastype_list.append(int(BiasType.AFFINE))
        act_trnid_list.append((rigid_jnt, -1))
        act_ctrllimited_list.append(False)
        act_forcelimited_list.append(False)
        act_ctrlrange_list.append((0.0, 0.0))
        act_forcerange_list.append((0.0, 0.0))
        act_gainprm_list.append(np.asarray(gainprm, dtype=np.float32))
        act_biasprm_list.append(np.asarray(biasprm, dtype=np.float32))
        act_gear_list.append(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
        act_ctrl_source_list.append(0)
        act_to_newton_idx_list.append(ai if is_position else -(ai + 2))
        act_to_target_q_idx_list.append(tq if is_position else -1)
        act_to_target_q_axis_idx_list.append(-1)
        act_to_ball_jnt_list.append(-1)
        axis_to_actuator[ai, 0 if is_position else 1] = aid
        return aid

    # Articulated joints and dynamic standalone roots.
    joints_with_bodies = np.concatenate((joint_order, joints_dynamic_roots))
    for j_raw in joints_with_bodies:
        j = int(j_raw)
        parent = int(joint_parent[j])
        jtype = int(joint_type[j])
        lin_cnt, ang_cnt = int(joint_dof_dim[j, 0]), int(joint_dof_dim[j, 1])
        is_fixed_root = parent == -1 and (
            jtype == int(JointType.FIXED)
            or (jtype == int(JointType.D6) and lin_cnt + ang_cnt == 0)
        )
        rigid_body, parent, child, child_kin, jtype, cx = add_body_for_joint(
            j, mocap=is_fixed_root
        )
        qd_start = int(joint_qd_start[j])
        tq_start = int(joint_target_q_start[j])
        jname_base = model.joint_label[j].replace("/", "_")

        joint_rigid_dof_start[j] = len(d_bodyid_list)
        joint_rigid_qpos_start[j] = len(qpos0_list)
        body_jnt_start = len(j_type_list)
        body_dof_start = len(d_bodyid_list)
        parent_dof = last_ancestor_dof(rigid_body)

        if jtype == int(JointType.FREE):
            jid = len(j_type_list)
            model_joint_to_rigid_joint[j] = jid
            j_type_list.append(int(RigidJointType.FREE))
            j_qposadr_list.append(len(qpos0_list))
            j_dofadr_list.append(len(d_bodyid_list))
            j_bodyid_list.append(rigid_body)
            j_limited_list.append(0)
            j_actfrclimited_list.append(False)
            j_actgravcomp_list.append(0)
            j_solref_list.append(_DEFAULT_SOLREF.copy())
            j_solimp_list.append(_DEFAULT_SOLIMP.copy())
            j_pos_list.append(np.zeros(3, dtype=np.float32))
            j_axis_list.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
            j_stiffness_list.append(0.0)
            j_range_list.append(np.zeros(2, dtype=np.float32))
            j_actfrcrange_list.append(np.zeros(2, dtype=np.float32))
            j_margin_list.append(0.0)
            j_names_list.append(jname_base)
            j_to_newton_dof_list.append(qd_start)

            q0 = np.concatenate([b_pos[rigid_body], b_quat[rigid_body]]).astype(
                np.float32
            )
            qpos0_list.extend(q0.tolist())
            qpos_spring_list.extend(q0.tolist())
            for k in range(6):
                cur_dof = len(d_bodyid_list)
                d_bodyid_list.append(rigid_body)
                d_jntid_list.append(jid)
                d_parentid_list.append(parent_dof if k == 0 else cur_dof - 1)
                arm = (
                    KINEMATIC_ARMATURE
                    if child_kin
                    else float(joint_armature[qd_start + k])
                )
                d_armature_list.append(arm)
                d_damping_list.append(0.0)
                d_frictionloss_list.append(0.0)
                d_solref_list.append(_DEFAULT_SOLREF.copy())
                d_solimp_list.append(_DEFAULT_SOLIMP.copy())
                d_to_newton_dof_list.append(qd_start + k)

        elif jtype in (
            int(JointType.PRISMATIC),
            int(JointType.REVOLUTE),
            int(JointType.D6),
        ):
            jpos = np.asarray(cx[:3], dtype=np.float32)
            jrot = np.asarray(cx[3:7], dtype=np.float64)
            multi = lin_cnt + ang_cnt > 1

            for i in range(lin_cnt + ang_cnt):
                is_ang = i >= lin_cnt
                ai = qd_start + i
                axis = _quat_rot_xyzw(jrot, joint_axis[ai]).astype(np.float32)
                an = float(np.linalg.norm(axis))
                if an > 0.0:
                    axis = axis / an
                jid = len(j_type_list)
                if i == 0:
                    model_joint_to_rigid_joint[j] = jid

                lower = float(joint_limit_lower[ai])
                upper = float(joint_limit_upper[ai])
                limited = 0 if (lower <= -_MAXVAL and upper >= _MAXVAL) else 1
                if (
                    limited
                    and jnt_solref_limit_attr is not None
                    and (
                        jnt_solref_limit_mode_attr is None
                        or int(jnt_solref_limit_mode_attr[ai]) == 1
                    )
                    and np.any(jnt_solref_limit_attr[ai] != 0.0)
                ):
                    jsolref = np.asarray(jnt_solref_limit_attr[ai], dtype=np.float32)
                else:
                    jsolref = _DEFAULT_SOLREF.copy()
                jsolimp = (
                    np.asarray(jnt_solimp_limit_attr[ai], dtype=np.float32)
                    if jnt_solimp_limit_attr is not None
                    else _DEFAULT_SOLIMP.copy()
                )
                dsolref = (
                    np.asarray(dof_solref_attr[ai], dtype=np.float32)
                    if dof_solref_attr is not None
                    else _DEFAULT_SOLREF.copy()
                )
                dsolimp = (
                    np.asarray(dof_solimp_attr[ai], dtype=np.float32)
                    if dof_solimp_attr is not None
                    else _DEFAULT_SOLIMP.copy()
                )
                eff = float(joint_effort_limit[ai])
                axname = jname_base
                if multi:
                    axname += "_ang" if is_ang else "_lin"
                    sub = (i - lin_cnt) if is_ang else i
                    if (ang_cnt if is_ang else lin_cnt) > 1:
                        axname += str(sub)

                j_type_list.append(
                    int(RigidJointType.HINGE if is_ang else RigidJointType.SLIDE)
                )
                j_qposadr_list.append(len(qpos0_list))
                j_dofadr_list.append(len(d_bodyid_list))
                j_bodyid_list.append(rigid_body)
                j_limited_list.append(limited)
                j_actfrclimited_list.append(True)
                j_actgravcomp_list.append(
                    int(bool(jnt_actgravcomp_attr[ai]))
                    if jnt_actgravcomp_attr is not None
                    else 0
                )
                j_solref_list.append(jsolref)
                j_solimp_list.append(jsolimp)
                j_pos_list.append(jpos)
                j_axis_list.append(axis)
                j_stiffness_list.append(
                    float(joint_stiffness[ai]) if joint_stiffness is not None else 0.0
                )
                j_range_list.append(np.array([lower, upper], dtype=np.float32))
                j_actfrcrange_list.append(np.array([-eff, eff], dtype=np.float32))
                j_margin_list.append(
                    float(joint_limit_margin[ai])
                    if joint_limit_margin is not None
                    else 0.0
                )
                j_names_list.append(axname)
                j_to_newton_dof_list.append(ai)

                qpos0_list.append(0.0)
                qpos_spring_list.append(0.0)

                cur_dof = len(d_bodyid_list)
                d_bodyid_list.append(rigid_body)
                d_jntid_list.append(jid)
                d_parentid_list.append(parent_dof if i == 0 else cur_dof - 1)
                d_armature_list.append(
                    KINEMATIC_ARMATURE if child_kin else float(joint_armature[ai])
                )
                d_damping_list.append(
                    float(joint_damping[ai]) if joint_damping is not None else 0.0
                )
                d_frictionloss_list.append(float(joint_friction[ai]))
                d_solref_list.append(dsolref)
                d_solimp_list.append(dsolimp)
                d_to_newton_dof_list.append(ai)

                mode = int(joint_target_mode[ai])
                if mode != int(JointTargetMode.NONE):
                    kp = float(joint_target_ke[ai])
                    kd = float(joint_target_kd[ai])
                    tq = tq_start + i
                    if mode == int(JointTargetMode.POSITION):
                        add_joint_actuator(
                            jid,
                            ai,
                            tq,
                            [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, -kp, -kd, 0, 0, 0, 0, 0, 0, 0],
                            True,
                        )
                    elif mode == int(JointTargetMode.POSITION_VELOCITY):
                        add_joint_actuator(
                            jid,
                            ai,
                            tq,
                            [kp, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, -kp, 0, 0, 0, 0, 0, 0, 0, 0],
                            True,
                        )
                    if mode in (
                        int(JointTargetMode.VELOCITY),
                        int(JointTargetMode.POSITION_VELOCITY),
                    ):
                        add_joint_actuator(
                            jid,
                            ai,
                            tq,
                            [kd, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, -kd, 0, 0, 0, 0, 0, 0, 0],
                            False,
                        )

        elif jtype != int(JointType.FIXED):
            raise NotImplementedError(
                f"Joint type {JointType(jtype).name} is not supported by rigid compiler"
            )

        nj_added = len(j_type_list) - body_jnt_start
        nd_added = len(d_bodyid_list) - body_dof_start
        if nj_added > 0:
            b_jntadr[rigid_body] = body_jnt_start
            b_jntnum[rigid_body] = nj_added
        if nd_added > 0:
            b_dofadr[rigid_body] = body_dof_start
            b_dofnum[rigid_body] = nd_added

        add_geoms_for_body(child)

    # Compute body_rootid, body_weldid, dof_treeid, tree_dofadr, tree_dofnum.
    nbody = len(b_parent)
    njnt = len(j_type_list)
    nv = len(d_bodyid_list)
    nq = len(qpos0_list)
    ngeom = len(g_type_list)
    nu = len(act_trntype_list)

    body_parentid_np = np.asarray(b_parent, dtype=np.int32)
    body_dofadr_np = np.asarray(b_dofadr, dtype=np.int32)
    body_dofnum_np = np.asarray(b_dofnum, dtype=np.int32)
    body_mocapid_np = np.asarray(b_mocapid, dtype=np.int32)
    dof_bodyid_np = np.asarray(d_bodyid_list, dtype=np.int32)
    dof_parentid_np = np.asarray(d_parentid_list, dtype=np.int32)

    body_rootid_np = np.zeros(nbody, dtype=np.int32)
    body_weldid_np = np.zeros(nbody, dtype=np.int32)
    for b in range(1, nbody):
        p = int(body_parentid_np[b])
        body_rootid_np[b] = b if p == 0 else body_rootid_np[p]
        body_weldid_np[b] = (
            b
            if (body_dofnum_np[b] > 0 or body_mocapid_np[b] >= 0)
            else body_weldid_np[p]
        )

    dof_treeid_np = np.zeros(nv, dtype=np.int32)
    tree_starts: list[int] = []
    tree_sizes: list[int] = []
    root_to_tree: dict[int, int] = {}
    for d_idx in range(nv):
        root = int(body_rootid_np[int(dof_bodyid_np[d_idx])])
        if root not in root_to_tree:
            root_to_tree[root] = len(tree_starts)
            tree_starts.append(d_idx)
            tree_sizes.append(0)
        tid = root_to_tree[root]
        dof_treeid_np[d_idx] = tid
        tree_sizes[tid] += 1
    tree_dofadr_np = np.asarray(tree_starts, dtype=np.int32)
    tree_dofnum_np = np.asarray(tree_sizes, dtype=np.int32)

    # Equalities (custom equality constraints + mimic joints).
    eq_type_list: list[int] = []
    eq_obj1_list: list[int] = []
    eq_obj2_list: list[int] = []
    eq_objtype_list: list[int] = []
    eq_solref_list: list[np.ndarray] = []
    eq_solimp_list: list[np.ndarray] = []
    eq_data_list: list[np.ndarray] = []
    eq_active_list: list[bool] = []
    eq_to_newton_eq_list: list[int] = []
    eq_to_newton_mimic_list: list[int] = []

    for i_raw in selected_constraints:
        i = int(i_raw)
        etype = int(eq_type_attr[i])
        data_row = np.zeros(12, dtype=np.float32)
        if etype == int(EqType.CONNECT):
            o1 = body_mapping[int(eq_body1_attr[i])]
            o2 = body_mapping[int(eq_body2_attr[i])]
            otype = (
                int(eq_objtype_attr[i])
                if eq_objtype_attr is not None and int(eq_objtype_attr[i]) >= 0
                else int(ObjType.BODY)
            )
            data_row[0:3] = eq_anchor_attr[i]
        elif etype == int(EqType.WELD):
            o1 = body_mapping[int(eq_body1_attr[i])]
            o2 = body_mapping[int(eq_body2_attr[i])]
            otype = (
                int(eq_objtype_attr[i])
                if eq_objtype_attr is not None and int(eq_objtype_attr[i]) >= 0
                else int(ObjType.BODY)
            )
            data_row[0:3] = eq_anchor_attr[i]
            rp = eq_relpose_attr[i]
            data_row[3:6] = rp[:3]
            data_row[6:10] = _quat_xyzw_to_wxyz(rp[3:7]).astype(np.float32)
            data_row[10] = float(eq_torquescale_attr[i])
        elif etype == int(EqType.JOINT):
            o1 = model_joint_to_rigid_joint[int(eq_joint1_attr[i])]
            o2 = model_joint_to_rigid_joint[int(eq_joint2_attr[i])]
            otype = int(ObjType.UNKNOWN)
            data_row[0:5] = eq_polycoef_attr[i]
            data_row[10] = 1.0
        else:
            continue

        eq_type_list.append(etype)
        eq_obj1_list.append(o1)
        eq_obj2_list.append(o2)
        eq_objtype_list.append(otype)
        eq_solref_list.append(
            np.asarray(eq_solref_attr[i], dtype=np.float32)
            if eq_solref_attr is not None
            else _DEFAULT_SOLREF.copy()
        )
        eq_solimp_list.append(
            np.asarray(eq_solimp_attr[i], dtype=np.float32)
            if eq_solimp_attr is not None
            else _DEFAULT_SOLIMP.copy()
        )
        eq_data_list.append(data_row)
        eq_active_list.append(bool(eq_enabled_attr[i]))
        eq_to_newton_eq_list.append(i)
        eq_to_newton_mimic_list.append(-1)

    for mi_raw in selected_mimics:
        mi = int(mi_raw)
        j0 = int(mimic_j0[mi])
        j1 = int(mimic_j1[mi])
        if j0 not in model_joint_to_rigid_joint or j1 not in model_joint_to_rigid_joint:
            continue
        data_row = np.zeros(12, dtype=np.float32)
        data_row[0] = float(mimic_c0[mi])
        data_row[1] = float(mimic_c1[mi])
        data_row[10] = 1.0
        eq_type_list.append(int(EqType.JOINT))
        eq_obj1_list.append(model_joint_to_rigid_joint[j0])
        eq_obj2_list.append(model_joint_to_rigid_joint[j1])
        eq_objtype_list.append(int(ObjType.UNKNOWN))
        eq_solref_list.append(_DEFAULT_SOLREF.copy())
        eq_solimp_list.append(_DEFAULT_SOLIMP.copy())
        eq_data_list.append(data_row)
        eq_active_list.append(bool(mimic_enabled[mi]))
        eq_to_newton_eq_list.append(-1)
        eq_to_newton_mimic_list.append(mi)

    neq = len(eq_type_list)

    # Explicit contact pairs.
    p_dim_list: list[int] = []
    p_g1_list: list[int] = []
    p_g2_list: list[int] = []
    p_solref_list: list[np.ndarray] = []
    p_solreffric_list: list[np.ndarray] = []
    p_solimp_list: list[np.ndarray] = []
    p_margin_list: list[float] = []
    p_gap_list: list[float] = []
    p_fric_list: list[np.ndarray] = []
    p_to_newton_list: list[int] = []

    if (
        pair_count_total > 0
        and pair_world_attr is not None
        and pair_geom1_attr is not None
        and pair_geom2_attr is not None
    ):
        p_condim_attr = get_attr("pair_condim")
        p_solref_attr = get_attr("pair_solref")
        p_solreffric_attr = get_attr("pair_solreffriction")
        p_solimp_attr = get_attr("pair_solimp")
        p_margin_attr = get_attr("pair_margin")
        p_gap_attr = get_attr("pair_gap")
        p_fric_attr = get_attr("pair_friction")
        for pi in range(min(pair_count_total, len(pair_world_attr))):
            pw = int(pair_world_attr[pi])
            if pw != first_world and pw >= 0:
                continue
            s1, s2 = int(pair_geom1_attr[pi]), int(pair_geom2_attr[pi])
            if s1 not in shape_to_geom or s2 not in shape_to_geom:
                continue
            g1, g2 = shape_to_geom[s1], shape_to_geom[s2]
            if g1 > g2:
                g1, g2 = g2, g1
            p_dim_list.append(
                int(p_condim_attr[pi]) if p_condim_attr is not None else 3
            )
            p_g1_list.append(g1)
            p_g2_list.append(g2)
            p_solref_list.append(
                np.asarray(p_solref_attr[pi], dtype=np.float32)
                if p_solref_attr is not None
                else _DEFAULT_SOLREF.copy()
            )
            p_solreffric_list.append(
                np.asarray(p_solreffric_attr[pi], dtype=np.float32)
                if p_solreffric_attr is not None
                else _DEFAULT_SOLREF.copy()
            )
            p_solimp_list.append(
                np.asarray(p_solimp_attr[pi], dtype=np.float32)
                if p_solimp_attr is not None
                else _DEFAULT_SOLIMP.copy()
            )
            p_margin_list.append(
                float(p_margin_attr[pi]) if p_margin_attr is not None else 0.0
            )
            p_gap_list.append(float(p_gap_attr[pi]) if p_gap_attr is not None else 0.0)
            p_fric_list.append(
                np.asarray(p_fric_attr[pi], dtype=np.float32)
                if p_fric_attr is not None
                else _DEFAULT_PAIR_FRICTION.copy()
            )
            p_to_newton_list.append(pi)

    npair = len(p_dim_list)
    if npair > 1:
        pair_order = sorted(range(npair), key=lambda k: (p_g1_list[k], p_g2_list[k]))
        p_dim_list = [p_dim_list[k] for k in pair_order]
        p_g1_list = [p_g1_list[k] for k in pair_order]
        p_g2_list = [p_g2_list[k] for k in pair_order]
        p_solref_list = [p_solref_list[k] for k in pair_order]
        p_solreffric_list = [p_solreffric_list[k] for k in pair_order]
        p_solimp_list = [p_solimp_list[k] for k in pair_order]
        p_margin_list = [p_margin_list[k] for k in pair_order]
        p_gap_list = [p_gap_list[k] for k in pair_order]
        p_fric_list = [p_fric_list[k] for k in pair_order]
        p_to_newton_list = [p_to_newton_list[k] for k in pair_order]

    # Body exclusion signatures.
    exclude_sigs: list[int] = []
    for nb1, nb2 in body_filters:
        mb1, mb2 = body_mapping[nb1], body_mapping[nb2]
        lo, hi = (mb1, mb2) if mb1 <= mb2 else (mb2, mb1)
        exclude_sigs.append((lo << 16) + hi)
    exclude_sig_np = np.asarray(sorted(set(exclude_sigs)), dtype=np.int64)

    # Body contype/conaffinity & collision pair tables.
    geom_bodyid_np = np.asarray(g_bodyid_list, dtype=np.int32)
    geom_type_np = np.asarray(g_type_list, dtype=np.int32)
    geom_contype_np = np.asarray(g_contype_list, dtype=np.int32)
    geom_conaffinity_np = np.asarray(g_conaffinity_list, dtype=np.int32)
    body_contype_np = np.zeros(nbody, dtype=np.int32)
    body_conaffinity_np = np.zeros(nbody, dtype=np.int32)
    if ngeom > 0:
        np.bitwise_or.at(body_contype_np, geom_bodyid_np, geom_contype_np)
        np.bitwise_or.at(body_conaffinity_np, geom_bodyid_np, geom_conaffinity_np)

    pair_geom1_np = np.asarray(p_g1_list, dtype=np.int32)
    pair_geom2_np = np.asarray(p_g2_list, dtype=np.int32)
    pair_tables = compute_collision_pairs(
        geom_bodyid=geom_bodyid_np,
        geom_type=geom_type_np,
        geom_contype=geom_contype_np,
        geom_conaffinity=geom_conaffinity_np,
        body_weldid=body_weldid_np,
        body_parentid=body_parentid_np,
        body_dofnum=body_dofnum_np,
        disableflags=disableflags,
        pair_geom1=pair_geom1_np,
        pair_geom2=pair_geom2_np,
        exclude_signature=exclude_sig_np,
    )

    # Tree & CSR mass-matrix topology.
    topo = build_tree_topology(
        nbody=nbody,
        nv=nv,
        body_parentid=body_parentid_np,
        body_dofadr=body_dofadr_np,
        body_dofnum=body_dofnum_np,
        dof_parentid=dof_parentid_np,
        tree_dofadr=tree_dofadr_np,
        tree_dofnum=tree_dofnum_np,
        solver_type=solver_int,
        device=device,
    )

    nmaxcondim = max(
        [1, *(g_condim_list), *(p_dim_list)],
    )
    nmaxpyramid = max(1, 2 * (nmaxcondim - 1))

    # Mesh arrays.
    nmesh = len(mesh_vertadr_list)
    mesh_vert_np = (
        np.concatenate(mesh_vert_chunks, axis=0)
        if mesh_vert_chunks
        else np.zeros((0, 3), dtype=np.float32)
    )
    mesh_graph_np = (
        np.concatenate(mesh_graph_chunks, axis=0)
        if mesh_graph_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polynormal_np = (
        np.concatenate(mesh_polynormal_chunks, axis=0)
        if mesh_polynormal_chunks
        else np.zeros((0, 3), dtype=np.float32)
    )
    mesh_polyvertadr_np = (
        np.concatenate(mesh_polyvertadr_chunks, axis=0)
        if mesh_polyvertadr_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polyvertnum_np = (
        np.concatenate(mesh_polyvertnum_chunks, axis=0)
        if mesh_polyvertnum_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polyvert_np = (
        np.concatenate(mesh_polyvert_chunks, axis=0)
        if mesh_polyvert_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polymapadr_np = (
        np.concatenate(mesh_polymapadr_chunks, axis=0)
        if mesh_polymapadr_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polymapnum_np = (
        np.concatenate(mesh_polymapnum_chunks, axis=0)
        if mesh_polymapnum_chunks
        else np.zeros(0, dtype=np.int32)
    )
    mesh_polymap_np = (
        np.concatenate(mesh_polymap_chunks, axis=0)
        if mesh_polymap_chunks
        else np.zeros(0, dtype=np.int32)
    )
    npolygonmax = int(mesh_polyvertnum_np.max()) if mesh_polyvertnum_np.size > 0 else 0
    nmeshdegmax = int(mesh_polymapnum_np.max()) if mesh_polymapnum_np.size > 0 else 0

    def tile_2d(
        arr: np.ndarray, dtype: Any, empty_shape: tuple[int, ...] = ()
    ) -> wp.array:
        if arr.size == 0:
            return wp.zeros((nworld, *empty_shape), dtype=dtype)
        tiled = np.broadcast_to(arr[None, ...], (nworld, *arr.shape)).copy()
        return wp.array(tiled, dtype=dtype)

    gravity_np = np.asarray(model.gravity.numpy(), dtype=np.float32)
    if gravity_np.ndim == 1:
        gravity_w = np.broadcast_to(gravity_np[None, :], (nworld, 3)).copy()
    else:
        gravity_w = np.broadcast_to(gravity_np[:nworld], (nworld, 3)).copy()

    mocap_bodyid_np = np.flatnonzero(body_mocapid_np >= 0).astype(np.int32)
    if mocap_bodyid_np.size > 0:
        mocap_bodyid_np = mocap_bodyid_np[np.argsort(body_mocapid_np[mocap_bodyid_np])]

    jnt_type_np = np.asarray(j_type_list, dtype=np.int32)
    jnt_limited_np = np.asarray(j_limited_list, dtype=np.int32)
    jnt_lim_sh = np.flatnonzero(
        (jnt_limited_np != 0)
        & np.isin(jnt_type_np, (int(RigidJointType.SLIDE), int(RigidJointType.HINGE)))
    ).astype(np.int32)
    jnt_lim_ball = np.flatnonzero(
        (jnt_limited_np != 0) & (jnt_type_np == int(RigidJointType.BALL))
    ).astype(np.int32)

    eq_type_np = np.asarray(eq_type_list, dtype=np.int32)
    eq_connect_adr_np = np.flatnonzero(eq_type_np == int(EqType.CONNECT)).astype(
        np.int32
    )
    eq_wld_adr_np = np.flatnonzero(eq_type_np == int(EqType.WELD)).astype(np.int32)
    eq_jnt_adr_np = np.flatnonzero(eq_type_np == int(EqType.JOINT)).astype(np.int32)

    with wp.ScopedDevice(device):
        opt = RigidOption(
            timestep=wp.full((nworld,), 0.002, dtype=wp.float32),
            tolerance=wp.full((nworld,), float(tolerance), dtype=wp.float32),
            ls_tolerance=wp.full((nworld,), float(ls_tolerance), dtype=wp.float32),
            noslip_tolerance=wp.full(
                (nworld,), float(noslip_tolerance), dtype=wp.float32
            ),
            impratio_invsqrt=wp.full(
                (nworld,), 1.0 / np.sqrt(max(float(impratio), 1e-12)), dtype=wp.float32
            ),
            gravity=wp.array(gravity_w, dtype=wp.vec3),
            integrator=integrator_int,
            cone=cone_int,
            solver=solver_int,
            iterations=int(iterations),
            ls_iterations=int(ls_iterations),
            noslip_iterations=int(noslip_iterations),
            disableflags=disableflags,
            enableflags=enableflags,
            broadphase=int(pair_tables["broadphase"]),
            broadphase_filter=int(
                BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE | BroadphaseFilter.OBB
            ),
            ccd_iterations=35,
            ccd_tolerance=wp.full((1,), 1.0e-6, dtype=wp.float32),
            run_collision_detection=bool(use_native_contacts and not disable_contacts),
            run_rne_postconstraint=False,
            deterministic=False,
            graph_conditional=True,
            warn_overflow=False,
        )

        block_dim = RigidBlockDim()
        block_dim.linesearch_iterative = 32
        nv_block = max(32, min(256, ((nv + 31) // 32) * 32))
        block_dim.update_gradient_grad = nv_block
        block_dim.solve_beta_accumulate = nv_block
        block_dim.solve_search_update_cg = nv_block
        block_dim.solve_init_search_cg = nv_block

        m = RigidModel(
            nq=nq,
            nv=nv,
            nu=nu,
            na=0,
            nbody=nbody,
            njnt=njnt,
            ngeom=ngeom,
            nsite=0,
            ncam=0,
            nlight=0,
            nmesh=nmesh,
            nflex=0,
            nhfield=0,
            ntendon=0,
            nsensor=0,
            nplugin=0,
            nactuator=nu,
            nacttrnbody=0,
            neq=neq,
            npair=npair,
            nmocap=mocap_count,
            nhistory=0,
            nC=topo["nC"],
            nv_pad=topo["nv_pad"],
            is_sparse=topo["is_sparse"],
            has_fluid=False,
            has_sdf_geom=False,
            flg_adhesion=False,
            flg_surfacevel=False,
            nmaxcondim=nmaxcondim,
            nmaxpyramid=nmaxpyramid,
            npolygonmax=npolygonmax,
            nmeshdegmax=nmeshdegmax,
            sensor_rne_postconstraint=False,
            opt=opt,
            block_dim=block_dim,
            callback=RigidCallback(),
            qpos0=tile_2d(np.asarray(qpos0_list, dtype=np.float32), wp.float32, (nq,)),
            qpos_spring=tile_2d(
                np.asarray(qpos_spring_list, dtype=np.float32), wp.float32, (nq,)
            ),
            body_parentid=wp.array(body_parentid_np, dtype=wp.int32),
            body_rootid=wp.array(body_rootid_np, dtype=wp.int32),
            body_weldid=wp.array(body_weldid_np, dtype=wp.int32),
            body_jntadr=wp.array(np.asarray(b_jntadr, dtype=np.int32), dtype=wp.int32),
            body_jntnum=wp.array(np.asarray(b_jntnum, dtype=np.int32), dtype=wp.int32),
            body_dofadr=wp.array(body_dofadr_np, dtype=wp.int32),
            body_dofnum=wp.array(body_dofnum_np, dtype=wp.int32),
            body_geomadr=wp.array(
                np.asarray(b_geomadr, dtype=np.int32), dtype=wp.int32
            ),
            body_geomnum=wp.array(
                np.asarray(b_geomnum, dtype=np.int32), dtype=wp.int32
            ),
            body_mocapid=wp.array(body_mocapid_np, dtype=wp.int32),
            mocap_bodyid=wp.array(mocap_bodyid_np, dtype=wp.int32),
            body_pos=tile_2d(np.asarray(b_pos, dtype=np.float32), wp.vec3, (nbody,)),
            body_quat=tile_2d(np.asarray(b_quat, dtype=np.float32), wp.quat, (nbody,)),
            body_ipos=tile_2d(np.asarray(b_ipos, dtype=np.float32), wp.vec3, (nbody,)),
            body_iquat=tile_2d(
                np.asarray(b_iquat, dtype=np.float32), wp.quat, (nbody,)
            ),
            body_mass=tile_2d(
                np.asarray(b_mass, dtype=np.float32), wp.float32, (nbody,)
            ),
            body_subtreemass=wp.zeros((nworld, nbody), dtype=wp.float32),
            body_inertia=tile_2d(
                np.asarray(b_inertia, dtype=np.float32), wp.vec3, (nbody,)
            ),
            body_invweight0=wp.zeros((nworld, nbody), dtype=wp.vec2),
            body_gravcomp=tile_2d(
                np.asarray(b_gravcomp, dtype=np.float32), wp.float32, (nbody,)
            ),
            body_contype=wp.array(body_contype_np, dtype=wp.int32),
            body_conaffinity=wp.array(body_conaffinity_np, dtype=wp.int32),
            body_tree=topo["body_tree"],
            body_subtreenum=topo["body_subtreenum"],
            body_isdofancestor=topo["body_isdofancestor"],
            jnt_type=wp.array(jnt_type_np, dtype=wp.int32),
            jnt_qposadr=wp.array(
                np.asarray(j_qposadr_list, dtype=np.int32), dtype=wp.int32
            ),
            jnt_dofadr=wp.array(
                np.asarray(j_dofadr_list, dtype=np.int32), dtype=wp.int32
            ),
            jnt_bodyid=wp.array(
                np.asarray(j_bodyid_list, dtype=np.int32), dtype=wp.int32
            ),
            jnt_limited=wp.array(jnt_limited_np, dtype=wp.int32),
            jnt_actfrclimited=wp.array(
                np.asarray(j_actfrclimited_list, dtype=bool), dtype=bool
            ),
            jnt_actgravcomp=wp.array(
                np.asarray(j_actgravcomp_list, dtype=np.int32), dtype=wp.int32
            ),
            jnt_solref=tile_2d(
                np.asarray(j_solref_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (njnt,),
            ),
            jnt_solimp=tile_2d(
                np.asarray(j_solimp_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 5), np.float32),
                vec5,
                (njnt,),
            ),
            jnt_pos=tile_2d(
                np.asarray(j_pos_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 3), np.float32),
                wp.vec3,
                (njnt,),
            ),
            jnt_axis=tile_2d(
                np.asarray(j_axis_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 3), np.float32),
                wp.vec3,
                (njnt,),
            ),
            jnt_stiffness=tile_2d(
                np.asarray(j_stiffness_list, dtype=np.float32), wp.float32, (njnt,)
            ),
            jnt_stiffnesspoly=wp.zeros((nworld, njnt), dtype=wp.vec2),
            jnt_range=tile_2d(
                np.asarray(j_range_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (njnt,),
            ),
            jnt_actfrcrange=tile_2d(
                np.asarray(j_actfrcrange_list, dtype=np.float32)
                if njnt
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (njnt,),
            ),
            jnt_margin=tile_2d(
                np.asarray(j_margin_list, dtype=np.float32), wp.float32, (njnt,)
            ),
            jnt_limited_slide_hinge_adr=wp.array(jnt_lim_sh, dtype=wp.int32),
            jnt_limited_ball_adr=wp.array(jnt_lim_ball, dtype=wp.int32),
            dof_bodyid=wp.array(dof_bodyid_np, dtype=wp.int32),
            dof_jntid=wp.array(
                np.asarray(d_jntid_list, dtype=np.int32), dtype=wp.int32
            ),
            dof_parentid=wp.array(dof_parentid_np, dtype=wp.int32),
            dof_treeid=wp.array(dof_treeid_np, dtype=wp.int32),
            dof_solref=tile_2d(
                np.asarray(d_solref_list, dtype=np.float32)
                if nv
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (nv,),
            ),
            dof_solimp=tile_2d(
                np.asarray(d_solimp_list, dtype=np.float32)
                if nv
                else np.zeros((0, 5), np.float32),
                vec5,
                (nv,),
            ),
            dof_frictionloss=tile_2d(
                np.asarray(d_frictionloss_list, dtype=np.float32), wp.float32, (nv,)
            ),
            dof_armature=tile_2d(
                np.asarray(d_armature_list, dtype=np.float32), wp.float32, (nv,)
            ),
            dof_damping=tile_2d(
                np.asarray(d_damping_list, dtype=np.float32), wp.float32, (nv,)
            ),
            dof_dampingpoly=wp.zeros((nworld, nv), dtype=wp.vec2),
            dof_invweight0=wp.zeros((nworld, nv), dtype=wp.float32),
            dof_tri_row=topo["dof_tri_row"],
            dof_tri_col=topo["dof_tri_col"],
            M_rowadr=topo["M_rowadr"],
            M_rownnz=topo["M_rownnz"],
            M_colind=topo["M_colind"],
            M_fullm_i=topo["M_fullm_i"],
            M_fullm_j=topo["M_fullm_j"],
            M_elemid=topo["M_elemid"],
            M_hinit_i=topo["M_hinit_i"],
            M_mulm_rowadr=topo["M_mulm_rowadr"],
            M_mulm_col=topo["M_mulm_col"],
            M_mulm_madr=topo["M_mulm_madr"],
            qLD_block_total=topo["qLD_block_total"],
            qLD_block_adr=topo["qLD_block_adr"],
            M_tiles=topo["M_tiles"],
            qLD_updates=topo["qLD_updates"],
            geom_type=wp.array(geom_type_np, dtype=wp.int32),
            geom_contype=wp.array(geom_contype_np, dtype=wp.int32),
            geom_conaffinity=wp.array(geom_conaffinity_np, dtype=wp.int32),
            geom_condim=wp.array(
                np.asarray(g_condim_list, dtype=np.int32), dtype=wp.int32
            ),
            geom_bodyid=wp.array(geom_bodyid_np, dtype=wp.int32),
            geom_dataid=tile_2d(
                np.asarray(g_dataid_list, dtype=np.int32), wp.int32, (ngeom,)
            ),
            geom_priority=wp.array(
                np.asarray(g_priority_list, dtype=np.int32), dtype=wp.int32
            ),
            geom_solmix=tile_2d(
                np.asarray(g_solmix_list, dtype=np.float32), wp.float32, (ngeom,)
            ),
            geom_solref=tile_2d(
                np.asarray(g_solref_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (ngeom,),
            ),
            geom_solimp=tile_2d(
                np.asarray(g_solimp_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 5), np.float32),
                vec5,
                (ngeom,),
            ),
            geom_size=tile_2d(
                np.asarray(g_size_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 3), np.float32),
                wp.vec3,
                (ngeom,),
            ),
            geom_aabb=tile_2d(
                np.asarray(g_aabb_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 2, 3), np.float32),
                wp.vec3,
                (ngeom, 2),
            ),
            geom_rbound=tile_2d(
                np.asarray(g_rbound_list, dtype=np.float32), wp.float32, (ngeom,)
            ),
            geom_pos=tile_2d(
                np.asarray(g_pos_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 3), np.float32),
                wp.vec3,
                (ngeom,),
            ),
            geom_quat=tile_2d(
                np.asarray(g_quat_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 4), np.float32),
                wp.quat,
                (ngeom,),
            ),
            geom_friction=tile_2d(
                np.asarray(g_friction_list, dtype=np.float32)
                if ngeom
                else np.zeros((0, 3), np.float32),
                wp.vec3,
                (ngeom,),
            ),
            geom_margin=tile_2d(
                np.asarray(g_margin_list, dtype=np.float32), wp.float32, (ngeom,)
            ),
            geom_gap=tile_2d(
                np.asarray(g_gap_list, dtype=np.float32), wp.float32, (ngeom,)
            ),
            geom_adhesion=wp.zeros((nworld, ngeom), dtype=wp.float32),
            geom_surfacevel=wp.zeros((nworld, ngeom), dtype=vec6),
            nxn_geom_pair=wp.array(pair_tables["nxn_geom_pair"], dtype=wp.vec2i),
            nxn_geom_pair_filtered=wp.array(
                pair_tables["nxn_geom_pair_filtered"], dtype=wp.vec2i
            ),
            nxn_pairid=wp.array(pair_tables["nxn_pairid"], dtype=wp.vec2i),
            nxn_pairid_filtered=wp.array(
                pair_tables["nxn_pairid_filtered"], dtype=wp.vec2i
            ),
            geom_pair_type_count=pair_tables["geom_pair_type_count"],
            exclude_signature=exclude_sig_np,
            pair_dim=wp.array(np.asarray(p_dim_list, dtype=np.int32), dtype=wp.int32),
            pair_geom1=wp.array(pair_geom1_np, dtype=wp.int32),
            pair_geom2=wp.array(pair_geom2_np, dtype=wp.int32),
            pair_solref=tile_2d(
                np.asarray(p_solref_list, dtype=np.float32)
                if npair
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (npair,),
            ),
            pair_solreffriction=tile_2d(
                np.asarray(p_solreffric_list, dtype=np.float32)
                if npair
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (npair,),
            ),
            pair_solimp=tile_2d(
                np.asarray(p_solimp_list, dtype=np.float32)
                if npair
                else np.zeros((0, 5), np.float32),
                vec5,
                (npair,),
            ),
            pair_margin=tile_2d(
                np.asarray(p_margin_list, dtype=np.float32), wp.float32, (npair,)
            ),
            pair_gap=tile_2d(
                np.asarray(p_gap_list, dtype=np.float32), wp.float32, (npair,)
            ),
            pair_friction=tile_2d(
                np.asarray(p_fric_list, dtype=np.float32)
                if npair
                else np.zeros((0, 5), np.float32),
                vec5,
                (npair,),
            ),
            pair_adhesion=wp.zeros((nworld, npair), dtype=wp.float32),
            mesh_vertadr=wp.array(
                np.asarray(mesh_vertadr_list, dtype=np.int32), dtype=wp.int32
            ),
            mesh_vertnum=wp.array(
                np.asarray(mesh_vertnum_list, dtype=np.int32), dtype=wp.int32
            ),
            mesh_vert=wp.array(mesh_vert_np, dtype=wp.vec3),
            mesh_graphadr=wp.array(
                np.asarray(mesh_graphadr_list, dtype=np.int32), dtype=wp.int32
            ),
            mesh_graph=wp.array(mesh_graph_np, dtype=wp.int32),
            mesh_polynum=wp.array(
                np.asarray(mesh_polynum_list, dtype=np.int32), dtype=wp.int32
            ),
            mesh_polyadr=wp.array(
                np.asarray(mesh_polyadr_list, dtype=np.int32), dtype=wp.int32
            ),
            mesh_polynormal=wp.array(mesh_polynormal_np, dtype=wp.vec3),
            mesh_polyvertadr=wp.array(mesh_polyvertadr_np, dtype=wp.int32),
            mesh_polyvertnum=wp.array(mesh_polyvertnum_np, dtype=wp.int32),
            mesh_polyvert=wp.array(mesh_polyvert_np, dtype=wp.int32),
            mesh_polymapadr=wp.array(mesh_polymapadr_np, dtype=wp.int32),
            mesh_polymapnum=wp.array(mesh_polymapnum_np, dtype=wp.int32),
            mesh_polymap=wp.array(mesh_polymap_np, dtype=wp.int32),
            mesh_pos=wp.array(
                np.asarray(mesh_center_list, dtype=np.float32).reshape(-1, 3),
                dtype=wp.vec3,
            ),
            site_bodyid=wp.zeros(0, dtype=wp.int32),
            site_pos=wp.zeros((nworld, 0), dtype=wp.vec3),
            site_quat=wp.zeros((nworld, 0), dtype=wp.quat),
            eq_type=wp.array(eq_type_np, dtype=wp.int32),
            eq_obj1id=wp.array(
                np.asarray(eq_obj1_list, dtype=np.int32), dtype=wp.int32
            ),
            eq_obj2id=wp.array(
                np.asarray(eq_obj2_list, dtype=np.int32), dtype=wp.int32
            ),
            eq_objtype=wp.array(
                np.asarray(eq_objtype_list, dtype=np.int32), dtype=wp.int32
            ),
            eq_solref=tile_2d(
                np.asarray(eq_solref_list, dtype=np.float32)
                if neq
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (neq,),
            ),
            eq_solimp=tile_2d(
                np.asarray(eq_solimp_list, dtype=np.float32)
                if neq
                else np.zeros((0, 5), np.float32),
                vec5,
                (neq,),
            ),
            eq_data=tile_2d(
                np.asarray(eq_data_list, dtype=np.float32)
                if neq
                else np.zeros((0, 12), np.float32),
                vec12,
                (neq,),
            ),
            eq_active0=wp.array(np.asarray(eq_active_list, dtype=bool), dtype=bool),
            eq_connect_adr=wp.array(eq_connect_adr_np, dtype=wp.int32),
            eq_wld_adr=wp.array(eq_wld_adr_np, dtype=wp.int32),
            eq_jnt_adr=wp.array(eq_jnt_adr_np, dtype=wp.int32),
            actuator_trntype=wp.array(
                np.asarray(act_trntype_list, dtype=np.int32), dtype=wp.int32
            ),
            actuator_dyntype=wp.array(
                np.asarray(act_dyntype_list, dtype=np.int32), dtype=wp.int32
            ),
            actuator_gaintype=wp.array(
                np.asarray(act_gaintype_list, dtype=np.int32), dtype=wp.int32
            ),
            actuator_biastype=wp.array(
                np.asarray(act_biastype_list, dtype=np.int32), dtype=wp.int32
            ),
            actuator_trnid=wp.array(
                np.asarray(act_trnid_list, dtype=np.int32)
                if nu
                else np.zeros((0, 2), np.int32),
                dtype=wp.vec2i,
            ),
            actuator_ctrllimited=wp.array(
                np.asarray(act_ctrllimited_list, dtype=bool), dtype=bool
            ),
            actuator_forcelimited=wp.array(
                np.asarray(act_forcelimited_list, dtype=bool), dtype=bool
            ),
            actuator_ctrlrange=tile_2d(
                np.asarray(act_ctrlrange_list, dtype=np.float32)
                if nu
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (nu,),
            ),
            actuator_forcerange=tile_2d(
                np.asarray(act_forcerange_list, dtype=np.float32)
                if nu
                else np.zeros((0, 2), np.float32),
                wp.vec2,
                (nu,),
            ),
            actuator_gainprm=tile_2d(
                np.asarray(act_gainprm_list, dtype=np.float32)
                if nu
                else np.zeros((0, 10), np.float32),
                vec10,
                (nu,),
            ),
            actuator_biasprm=tile_2d(
                np.asarray(act_biasprm_list, dtype=np.float32)
                if nu
                else np.zeros((0, 10), np.float32),
                vec10,
                (nu,),
            ),
            actuator_gear=tile_2d(
                np.asarray(act_gear_list, dtype=np.float32)
                if nu
                else np.zeros((0, 6), np.float32),
                wp.spatial_vector,
                (nu,),
            ),
            actuator_lengthrange=wp.zeros((nworld, nu), dtype=wp.vec2),
            actuator_acc0=wp.zeros((nworld, nu), dtype=wp.float32),
            actuator_ctrladr=wp.array(np.arange(nu, dtype=np.int32), dtype=wp.int32),
            actuator_ctrlnum=wp.ones(nu, dtype=wp.int32),
            jnt_names=tuple(j_names_list),
        )

        # Build Newton <-> Rigid mappings across worlds.
        bodies_per_world = model.body_count // max(model.world_count, 1)
        shapes_per_world = len(first_env_shapes)
        first_env_shape_base = (
            int(first_env_shapes.min()) if shapes_per_world > 0 else 0
        )

        rigid_body_to_model_np = np.full((nworld, nbody), -1, dtype=np.int32)
        for nb, mb in body_mapping.items():
            if nb >= 0:
                in_w = nb % bodies_per_world if separate_worlds else nb
                for w in range(nworld):
                    rigid_body_to_model_np[w, mb] = (
                        w * bodies_per_world + in_w if separate_worlds else nb
                    )

        rigid_geom_to_shape_np = np.full((nworld, ngeom), -1, dtype=np.int32)
        shape_to_rigid_geom_np = np.full(model.shape_count, -1, dtype=np.int32)
        for gid, abs_s in geom_to_shape.items():
            if int(shape_world[abs_s]) < 0 or not separate_worlds:
                rigid_geom_to_shape_np[:, gid] = abs_s
                shape_to_rigid_geom_np[abs_s] = gid
            else:
                rel_s = abs_s - first_env_shape_base
                for w in range(nworld):
                    ns = first_env_shape_base + w * shapes_per_world + rel_s
                    rigid_geom_to_shape_np[w, gid] = ns
                    if 0 <= ns < model.shape_count:
                        shape_to_rigid_geom_np[ns] = gid

        rigid_jnt_to_dof_np = np.full((nworld, njnt), -1, dtype=np.int32)
        for jid, ndof in enumerate(j_to_newton_dof_list):
            if ndof >= 0:
                in_w = ndof % dofs_per_world if separate_worlds else ndof
                for w in range(nworld):
                    rigid_jnt_to_dof_np[w, jid] = (
                        w * dofs_per_world + in_w if separate_worlds else ndof
                    )

        rigid_dof_to_model_dof_np = np.full((nworld, nv), -1, dtype=np.int32)
        for did, ndof in enumerate(d_to_newton_dof_list):
            if ndof >= 0:
                in_w = ndof % dofs_per_world if separate_worlds else ndof
                for w in range(nworld):
                    rigid_dof_to_model_dof_np[w, did] = (
                        w * dofs_per_world + in_w if separate_worlds else ndof
                    )

        newton_dof_to_body_np = np.full(model.joint_dof_count, -1, dtype=np.int32)
        body_free_qd_start_np = np.full(model.body_count, -1, dtype=np.int32)
        for j_all in range(model.joint_count):
            c_body = int(joint_child[j_all])
            qds = int(joint_qd_start[j_all])
            qde = int(joint_qd_start[j_all + 1])
            newton_dof_to_body_np[qds:qde] = c_body
            if int(joint_type[j_all]) == int(JointType.FREE):
                body_free_qd_start_np[c_body] = qds

        rigid_q_start_np = np.full(len(selected_joints), -1, dtype=np.int32)
        rigid_qd_start_np = np.full(len(selected_joints), -1, dtype=np.int32)
        for j_tpl, j_idx in enumerate(selected_joints):
            ji = int(j_idx)
            if ji in joint_rigid_qpos_start:
                rigid_q_start_np[j_tpl] = joint_rigid_qpos_start[ji]
                rigid_qd_start_np[j_tpl] = joint_rigid_dof_start[ji]

        eqs_per_world = (
            eq_count // max(model.world_count, 1) if separate_worlds else eq_count
        )
        mimics_per_world = (
            mimic_count // max(model.world_count, 1) if separate_worlds else mimic_count
        )
        rigid_eq_to_model_eq_np = np.full((nworld, neq), -1, dtype=np.int32)
        rigid_eq_to_model_mimic_np = np.full((nworld, neq), -1, dtype=np.int32)
        for eid, (ne_idx, nm_idx) in enumerate(
            zip(eq_to_newton_eq_list, eq_to_newton_mimic_list)
        ):
            if ne_idx >= 0:
                if (
                    separate_worlds
                    and eq_world_attr is not None
                    and int(eq_world_attr[ne_idx]) >= 0
                ):
                    in_w = ne_idx % max(eqs_per_world, 1)
                    for w in range(nworld):
                        rigid_eq_to_model_eq_np[w, eid] = w * eqs_per_world + in_w
                else:
                    rigid_eq_to_model_eq_np[:, eid] = ne_idx
            if nm_idx >= 0:
                if separate_worlds and int(mimic_world[nm_idx]) >= 0:
                    in_w = nm_idx % max(mimics_per_world, 1)
                    for w in range(nworld):
                        rigid_eq_to_model_mimic_np[w, eid] = w * mimics_per_world + in_w
                else:
                    rigid_eq_to_model_mimic_np[:, eid] = nm_idx

        pairs_per_world = (
            pair_count_total // max(model.world_count, 1)
            if separate_worlds
            else pair_count_total
        )
        rigid_pair_to_model_np = np.full((nworld, npair), -1, dtype=np.int32)
        for pid, np_idx in enumerate(p_to_newton_list):
            if (
                separate_worlds
                and pair_world_attr is not None
                and int(pair_world_attr[np_idx]) >= 0
            ):
                in_w = np_idx % max(pairs_per_world, 1)
                for w in range(nworld):
                    rigid_pair_to_model_np[w, pid] = w * pairs_per_world + in_w
            else:
                rigid_pair_to_model_np[:, pid] = np_idx

        eff_nconmax = 500 if nconmax is None else int(nconmax)
        eff_njmax = 500 if njmax is None else int(njmax)
        d = allocate_rigid_data(
            m,
            nworld=nworld,
            nconmax=eff_nconmax,
            njmax=eff_njmax,
            eq_active_init=np.asarray(eq_active_list, dtype=bool),
            device=device,
        )
        if m.nq > 0:
            wp.copy(d.qpos, m.qpos0)

        # Initialize mocap body poses from initial body_pos / body_quat.
        if mocap_count > 0:
            mpos = np.zeros((nworld, mocap_count, 3), dtype=np.float32)
            mquat = np.zeros((nworld, mocap_count, 4), dtype=np.float32)
            mquat[:, :, 0] = 1.0
            for mid_i, mb in enumerate(mocap_bodyid_np):
                mpos[:, mid_i] = b_pos[int(mb)]
                mquat[:, mid_i] = b_quat[int(mb)]
            d.mocap_pos.assign(mpos)
            d.mocap_quat.assign(mquat)

        compiled = CompiledRigidModel(
            newton_model=model,
            rigid_model=m,
            rigid_data=d,
            rigid_body_to_model=wp.array(rigid_body_to_model_np, dtype=wp.int32),
            rigid_geom_to_shape=wp.array(rigid_geom_to_shape_np, dtype=wp.int32),
            shape_to_rigid_geom=wp.array(shape_to_rigid_geom_np, dtype=wp.int32),
            rigid_jnt_to_dof=wp.array(rigid_jnt_to_dof_np, dtype=wp.int32),
            rigid_dof_to_model_dof=wp.array(rigid_dof_to_model_dof_np, dtype=wp.int32),
            newton_dof_to_body=wp.array(newton_dof_to_body_np, dtype=wp.int32),
            rigid_q_start=wp.array(rigid_q_start_np, dtype=wp.int32),
            rigid_qd_start=wp.array(rigid_qd_start_np, dtype=wp.int32),
            body_free_qd_start=wp.array(body_free_qd_start_np, dtype=wp.int32),
            rigid_actuator_ctrl_source=(
                wp.array(
                    np.asarray(act_ctrl_source_list, dtype=np.int32), dtype=wp.int32
                )
                if act_ctrl_source_list
                else None
            ),
            rigid_actuator_to_model_idx=(
                wp.array(
                    np.asarray(act_to_newton_idx_list, dtype=np.int32), dtype=wp.int32
                )
                if act_to_newton_idx_list
                else None
            ),
            rigid_actuator_to_model_target_q_idx=(
                wp.array(
                    np.asarray(act_to_target_q_idx_list, dtype=np.int32), dtype=wp.int32
                )
                if act_to_target_q_idx_list
                else None
            ),
            rigid_actuator_to_target_q_axis_idx=(
                wp.array(
                    np.asarray(act_to_target_q_axis_idx_list, dtype=np.int32),
                    dtype=wp.int32,
                )
                if act_to_target_q_axis_idx_list
                else None
            ),
            rigid_actuator_to_model_ball_jnt=(
                wp.array(
                    np.asarray(act_to_ball_jnt_list, dtype=np.int32), dtype=wp.int32
                )
                if act_to_ball_jnt_list
                else None
            ),
            rigid_eq_to_model_eq=wp.array(rigid_eq_to_model_eq_np, dtype=wp.int32),
            rigid_eq_to_model_mimic=wp.array(
                rigid_eq_to_model_mimic_np, dtype=wp.int32
            ),
            rigid_pair_to_model_pair=wp.array(rigid_pair_to_model_np, dtype=wp.int32),
            rigid_body_is_kinematic=wp.array(
                np.asarray(b_kinematic, dtype=bool), dtype=bool
            ),
            axis_to_actuator=axis_to_actuator,
            total_loop_joint_coords=total_loop_joint_coords,
            total_loop_joint_dofs=total_loop_joint_dofs,
            use_native_contacts=use_native_contacts,
            zero_margins_for_native_ccd=zero_margins_for_native_ccd,
            nworld=nworld,
            bodies_per_world=bodies_per_world,
            shapes_per_world=shapes_per_world,
            first_env_shape_base=first_env_shape_base,
        )

    # Sync per-world properties and compute derived constants (subtreemass, bounds, invweight0, solref).
    sync_model_properties(compiled, int(ModelFlags.ALL))
    rigid_kinematics.init_static_geom_frames(m, d)
    return compiled


def _sync_equality_rows(compiled: CompiledRigidModel) -> None:
    model = compiled.newton_model
    m, d = compiled.rigid_model, compiled.rigid_data
    if m.neq == 0:
        return
    custom = getattr(model, "rigid", None)
    eq_map = compiled.rigid_eq_to_model_eq.numpy()
    mimic_map = compiled.rigid_eq_to_model_mimic.numpy()
    eq_data = m.eq_data.numpy().copy()
    eq_active = d.eq_active.numpy().copy()
    eq_solref = m.eq_solref.numpy().copy()
    eq_solimp = m.eq_solimp.numpy().copy()

    if (
        custom is not None
        and getattr(custom, "equality_constraint_type", None) is not None
    ):
        etype = custom.equality_constraint_type.numpy()
        anchor = custom.equality_constraint_anchor.numpy()
        relpose = custom.equality_constraint_relpose.numpy()
        polycoef = custom.equality_constraint_polycoef.numpy()
        tscale = custom.equality_constraint_torquescale.numpy()
        enabled = custom.equality_constraint_enabled.numpy()
        sr_attr = getattr(custom, "eq_solref", None)
        si_attr = getattr(custom, "eq_solimp", None)
        sr_np = sr_attr.numpy() if sr_attr is not None else None
        si_np = si_attr.numpy() if si_attr is not None else None
        for w in range(compiled.nworld):
            for eid in range(m.neq):
                idx = int(eq_map[w, eid])
                if idx < 0:
                    continue
                eq_active[w, eid] = bool(enabled[idx])
                if sr_np is not None:
                    eq_solref[w, eid] = sr_np[idx]
                if si_np is not None:
                    eq_solimp[w, eid] = si_np[idx]
                kind = int(etype[idx])
                if kind == int(EqType.CONNECT):
                    eq_data[w, eid, 0:3] = anchor[idx]
                elif kind == int(EqType.WELD):
                    eq_data[w, eid, 0:3] = anchor[idx]
                    rp = relpose[idx]
                    eq_data[w, eid, 3:6] = rp[:3]
                    eq_data[w, eid, 6:10] = _quat_xyzw_to_wxyz(rp[3:7]).astype(
                        np.float32
                    )
                    eq_data[w, eid, 10] = float(tscale[idx])
                elif kind == int(EqType.JOINT):
                    eq_data[w, eid, 0:5] = polycoef[idx]

    if getattr(model, "constraint_mimic_count", 0):
        c0 = model.constraint_mimic_coef0.numpy()
        c1 = model.constraint_mimic_coef1.numpy()
        en = model.constraint_mimic_enabled.numpy()
        for w in range(compiled.nworld):
            for eid in range(m.neq):
                idx = int(mimic_map[w, eid])
                if idx < 0:
                    continue
                eq_active[w, eid] = bool(en[idx])
                eq_data[w, eid, 0] = float(c0[idx])
                eq_data[w, eid, 1] = float(c1[idx])
                eq_data[w, eid, 2:5] = 0.0

    m.eq_data.assign(eq_data)
    d.eq_active.assign(eq_active)
    m.eq_solref.assign(eq_solref)
    m.eq_solimp.assign(eq_solimp)


def _sync_shape_properties(compiled: CompiledRigidModel) -> None:
    model = compiled.newton_model
    m = compiled.rigid_model
    if m.ngeom == 0:
        return
    geom_map = compiled.rigid_geom_to_shape.numpy()
    shape_tf = model.shape_transform.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_mu = model.shape_material_mu.numpy()
    shape_mu_t = (
        model.shape_material_mu_torsional.numpy()
        if getattr(model, "shape_material_mu_torsional", None) is not None
        else np.full(model.shape_count, 0.005, dtype=np.float32)
    )
    shape_mu_r = (
        model.shape_material_mu_rolling.numpy()
        if getattr(model, "shape_material_mu_rolling", None) is not None
        else np.full(model.shape_count, 0.0001, dtype=np.float32)
    )
    shape_ke = model.shape_material_ke.numpy()
    shape_kd = model.shape_material_kd.numpy()
    shape_margin = model.shape_margin.numpy()
    shape_gap = model.shape_gap.numpy()
    custom = getattr(model, "rigid", None)
    sr_attr = getattr(custom, "solref", None) if custom is not None else None
    srm_attr = getattr(custom, "solref_mode", None) if custom is not None else None
    si_attr = getattr(custom, "geom_solimp", None) if custom is not None else None
    sm_attr = getattr(custom, "geom_solmix", None) if custom is not None else None
    sr_np = sr_attr.numpy() if sr_attr is not None else None
    srm_np = srm_attr.numpy() if srm_attr is not None else None
    si_np = si_attr.numpy() if si_attr is not None else None
    sm_np = sm_attr.numpy() if sm_attr is not None else None

    g_type = m.geom_type.numpy()
    g_dataid = m.geom_dataid.numpy()
    mesh_pos = m.mesh_pos.numpy()
    g_pos = m.geom_pos.numpy().copy()
    g_quat = m.geom_quat.numpy().copy()
    g_size = m.geom_size.numpy().copy()
    g_fric = m.geom_friction.numpy().copy()
    g_sr = m.geom_solref.numpy().copy()
    g_si = m.geom_solimp.numpy().copy()
    g_sm = m.geom_solmix.numpy().copy()
    g_margin = m.geom_margin.numpy().copy()
    g_gap = m.geom_gap.numpy().copy()

    for w in range(compiled.nworld):
        for g in range(m.ngeom):
            s = int(geom_map[w, g])
            if s < 0:
                continue
            tf = shape_tf[s]
            g_pos[w, g] = tf[:3]
            if g_dataid[w, g] >= 0:
                g_pos[w, g] += _quat_rot_xyzw(
                    np.asarray(tf[3:7], dtype=np.float64), mesh_pos[g_dataid[w, g]]
                )
            g_quat[w, g] = _quat_xyzw_to_wxyz(tf[3:7]).astype(np.float32)
            g_size[w, g] = _geom_size_from_shape(int(g_type[g]), shape_scale[s])
            g_fric[w, g] = [shape_mu[s], shape_mu_t[s], shape_mu_r[s]]
            mode = int(srm_np[s]) if srm_np is not None else 2
            if mode == 1 and sr_np is not None:
                g_sr[w, g] = sr_np[s]
            else:
                g_sr[w, g] = _convert_solref(float(shape_ke[s]), float(shape_kd[s]))
            if si_np is not None:
                g_si[w, g] = si_np[s]
            if sm_np is not None:
                g_sm[w, g] = float(sm_np[s])
            g_margin[w, g] = (
                0.0 if compiled.zero_margins_for_native_ccd else float(shape_margin[s])
            )
            g_gap[w, g] = float(shape_gap[s])

    m.geom_pos.assign(g_pos)
    m.geom_quat.assign(g_quat)
    m.geom_size.assign(g_size)
    m.geom_friction.assign(g_fric)
    m.geom_solref.assign(g_sr)
    m.geom_solimp.assign(g_si)
    m.geom_solmix.assign(g_sm)
    m.geom_margin.assign(g_margin)
    m.geom_gap.assign(g_gap)

    if m.npair > 0 and custom is not None:
        pair_map = compiled.rigid_pair_to_model_pair.numpy()
        for attr_name in (
            "pair_solref",
            "pair_solreffriction",
            "pair_solimp",
            "pair_margin",
            "pair_gap",
            "pair_friction",
        ):
            src = getattr(custom, attr_name, None)
            if src is None:
                continue
            src_np = src.numpy()
            dst_arr = getattr(m, attr_name)
            dst_np = dst_arr.numpy().copy()
            for w in range(compiled.nworld):
                for pid in range(m.npair):
                    pidx = int(pair_map[w, pid])
                    if pidx >= 0:
                        dst_np[w, pid] = src_np[pidx]
            dst_arr.assign(dst_np)


def _sync_dof_properties(compiled: CompiledRigidModel) -> None:
    model = compiled.newton_model
    m = compiled.rigid_model
    if m.nv == 0:
        return
    dof_map = compiled.rigid_dof_to_model_dof.numpy()
    dof_body = compiled.newton_dof_to_body.numpy()
    body_flags = model.body_flags.numpy()
    j_arm = model.joint_armature.numpy()
    j_fric = model.joint_friction.numpy()
    j_damp = (
        model.joint_damping.numpy()
        if getattr(model, "joint_damping", None) is not None
        else None
    )
    j_ke = model.joint_target_ke.numpy()
    j_kd = model.joint_target_kd.numpy()
    j_mode = model.joint_target_mode.numpy()
    j_ll = model.joint_limit_lower.numpy()
    j_lu = model.joint_limit_upper.numpy()
    j_eff = model.joint_effort_limit.numpy()

    d_arm = m.dof_armature.numpy().copy()
    d_damp = m.dof_damping.numpy().copy()
    d_fric = m.dof_frictionloss.numpy().copy()
    for w in range(compiled.nworld):
        for did in range(m.nv):
            nd = int(dof_map[w, did])
            if nd < 0:
                continue
            b = int(dof_body[nd])
            is_kin = b >= 0 and bool(int(body_flags[b]) & int(BodyFlags.KINEMATIC))
            d_arm[w, did] = KINEMATIC_ARMATURE if is_kin else float(j_arm[nd])
            if j_damp is not None:
                d_damp[w, did] = float(j_damp[nd])
            d_fric[w, did] = float(j_fric[nd])
    m.dof_armature.assign(d_arm)
    m.dof_damping.assign(d_damp)
    m.dof_frictionloss.assign(d_fric)

    if m.njnt > 0:
        jnt_map = compiled.rigid_jnt_to_dof.numpy()
        j_range = m.jnt_range.numpy().copy()
        j_eff_r = m.jnt_actfrcrange.numpy().copy()
        for w in range(compiled.nworld):
            for jid in range(m.njnt):
                nd = int(jnt_map[w, jid])
                if nd < 0:
                    continue
                j_range[w, jid] = [float(j_ll[nd]), float(j_lu[nd])]
                eff = float(j_eff[nd])
                j_eff_r[w, jid] = [-eff, eff]
        m.jnt_range.assign(j_range)
        m.jnt_actfrcrange.assign(j_eff_r)

    if m.nu > 0 and compiled.rigid_actuator_to_model_idx is not None:
        gain = m.actuator_gainprm.numpy().copy()
        bias = m.actuator_biasprm.numpy().copy()
        idx_arr = compiled.rigid_actuator_to_model_idx.numpy()
        dofs_per_world = model.joint_dof_count // max(model.world_count, 1)
        for w in range(compiled.nworld):
            for aid in range(m.nu):
                raw = int(idx_arr[aid])
                is_pos = raw >= 0
                tpl_dof = raw if is_pos else -(raw + 2)
                nd = (
                    w * dofs_per_world + (tpl_dof % dofs_per_world)
                    if compiled.nworld > 1
                    else tpl_dof
                )
                kp = float(j_ke[nd])
                kd = float(j_kd[nd])
                mode = int(j_mode[nd])
                if is_pos:
                    gain[w, aid, 0] = kp
                    bias[w, aid, 1] = -kp
                    bias[w, aid, 2] = (
                        -kd if mode == int(JointTargetMode.POSITION) else 0.0
                    )
                else:
                    gain[w, aid, 0] = kd
                    bias[w, aid, 2] = -kd
        m.actuator_gainprm.assign(gain)
        m.actuator_biasprm.assign(bias)


def sync_model_properties(compiled: CompiledRigidModel, flags: int) -> None:
    """Synchronize Newton model properties into ``compiled.rigid_model``/``rigid_data``."""
    model = compiled.newton_model
    m, d = compiled.rigid_model, compiled.rigid_data
    need_const_fixed = False
    need_const_0 = False

    class _Adapter:
        pass

    adapter = _Adapter()
    adapter.model = model
    adapter.rigid_model = m
    adapter.rigid_body_to_model = compiled.rigid_body_to_model
    adapter.rigid_jnt_to_dof = compiled.rigid_jnt_to_dof
    adapter._raw_solreflimit_validated = compiled.raw_solreflimit_validated

    if flags & int(ModelFlags.BODY_PROPERTIES):
        body_map = compiled.rigid_body_to_model.numpy()
        body_flags = model.body_flags.numpy()
        kin_arr = np.zeros(m.nbody, dtype=bool)
        for mb in range(1, m.nbody):
            nb = int(body_map[0, mb])
            if nb >= 0:
                kin_arr[mb] = bool(int(body_flags[nb]) & int(BodyFlags.KINEMATIC))
        compiled.rigid_body_is_kinematic.assign(kin_arr)
        _sync_dof_properties(compiled)
        need_const_0 = True

    if flags & int(ModelFlags.BODY_INERTIAL_PROPERTIES):
        model_conversion.update_inertial_properties(adapter)
        need_const_fixed = True
        need_const_0 = True

    if flags & int(ModelFlags.SHAPE_PROPERTIES):
        _sync_shape_properties(compiled)
        need_const_fixed = True

    if flags & (
        int(ModelFlags.JOINT_PROPERTIES)
        | int(ModelFlags.JOINT_DOF_PROPERTIES)
        | int(ModelFlags.ACTUATOR_PROPERTIES)
    ):
        _sync_dof_properties(compiled)
        need_const_0 = True

    if flags & int(ModelFlags.CONSTRAINT_PROPERTIES):
        _sync_equality_rows(compiled)
        need_const_0 = True

    if flags & int(ModelFlags.MODEL_PROPERTIES):
        grav = np.asarray(model.gravity.numpy(), dtype=np.float32)
        if grav.ndim == 1:
            grav = np.broadcast_to(grav[None, :], (compiled.nworld, 3)).copy()
        else:
            grav = np.broadcast_to(grav[: compiled.nworld], (compiled.nworld, 3)).copy()
        m.opt.gravity.assign(grav)

    if need_const_fixed:
        rigid_constants.set_const_fixed(m, d)
        rigid_kinematics.init_static_geom_frames(m, d)
    if need_const_0:
        rigid_constants.set_length_range(m, d)
        stages = getattr(compiled, "_constants_stages", None)
        if stages is None:
            stages = rigid_constants.prepare_constants(m)
            compiled._constants_stages = stages
        rigid_constants.set_const_0(m, d, stages=stages)
        model_conversion.update_solref_from_invweight0(adapter)
        compiled.raw_solreflimit_validated = adapter._raw_solreflimit_validated
