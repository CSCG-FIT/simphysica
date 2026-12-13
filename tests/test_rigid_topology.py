"""Verify local tree topology, pair-table rebuild, and convex-hull compilation."""

import numpy as np
import warp as wp

from simphysica.solvers.rigid_model import (
    compute_collision_pairs,
    rebuild_collision_pairs,
)
from simphysica.solvers.rigid_topology import (
    build_tree_topology,
    compile_convex_mesh_hull,
)
from simphysica.solvers.rigid_types import GeomType, SolverType


def test_tree_topology_branching_and_free_body():
    # World (0) -> base (1, dof 0) -> arm1 (2, dof 1) -> arm2 (3, dof 2)
    #                              -> branch (4, dof 3)
    # World (0) -> free_box (5, dofs 4..9)
    body_parentid = np.array([0, 0, 1, 2, 1, 0], dtype=np.int32)
    body_dofadr = np.array([0, 0, 1, 2, 3, 4], dtype=np.int32)
    body_dofnum = np.array([0, 1, 1, 1, 1, 6], dtype=np.int32)
    dof_parentid = np.array([-1, 0, 1, 0, -1, 4, 5, 6, 7, 8], dtype=np.int32)
    tree_dofadr = np.array([0, 4], dtype=np.int32)
    tree_dofnum = np.array([4, 6], dtype=np.int32)

    with wp.ScopedDevice("cpu"):
        got = build_tree_topology(
            nbody=6,
            nv=10,
            body_parentid=body_parentid,
            body_dofadr=body_dofadr,
            body_dofnum=body_dofnum,
            dof_parentid=dof_parentid,
            tree_dofadr=tree_dofadr,
            tree_dofnum=tree_dofnum,
            solver_type=SolverType.NEWTON,
            is_sparse=False,
            device="cpu",
        )
        assert got["nv_pad"] >= 10
        assert len(got["body_tree"]) == 4
        np.testing.assert_array_equal(got["body_tree"][0].numpy(), [0])
        np.testing.assert_array_equal(got["body_tree"][1].numpy(), [1, 5])
        np.testing.assert_array_equal(got["body_tree"][2].numpy(), [2, 4])
        np.testing.assert_array_equal(got["body_tree"][3].numpy(), [3])
        np.testing.assert_array_equal(
            got["body_subtreenum"].numpy(), [6, 4, 2, 1, 1, 1]
        )
        # Branching tree: dof 0 (1), dof 1 (2), dof 2 (3), dof 3 (2) -> 8 entries.
        # Free body: 6*(6+1)/2 = 21 entries -> total nC = 29.
        assert got["nC"] == 29
        np.testing.assert_array_equal(
            got["M_rownnz"].numpy(), [1, 2, 3, 2, 1, 2, 3, 4, 5, 6]
        )
        # Two tiles: 6-DOF scalar triangular tile (free body) + 4-DOF gathered tile (branching).
        sizes = sorted(t.size for t in got["M_tiles"])
        assert sizes == [4, 6]
        assert got["qLD_block_total"] == 4 * 4 + 6 * 6


def test_collision_pair_compute_and_mask_rebuild():
    geom_bodyid = np.array([0, 1, 2, 3], dtype=np.int32)
    geom_type = np.array(
        [GeomType.PLANE, GeomType.BOX, GeomType.SPHERE, GeomType.BOX], dtype=np.int32
    )
    body_weldid = np.array([0, 1, 2, 3], dtype=np.int32)
    body_parentid = np.array([0, 0, 1, 0], dtype=np.int32)
    body_dofnum = np.array([0, 1, 1, 6], dtype=np.int32)
    contype = np.array([1, 1, 1, 1], dtype=np.int32)
    conaffinity = np.array([1, 1, 1, 1], dtype=np.int32)
    pair_geom1 = np.array([0], dtype=np.int32)
    pair_geom2 = np.array([3], dtype=np.int32)

    tables = compute_collision_pairs(
        geom_bodyid=geom_bodyid,
        geom_type=geom_type,
        geom_contype=contype,
        geom_conaffinity=conaffinity,
        body_weldid=body_weldid,
        body_parentid=body_parentid,
        body_dofnum=body_dofnum,
        disableflags=0,
        pair_geom1=pair_geom1,
        pair_geom2=pair_geom2,
    )
    filtered = {tuple(p) for p in tables["nxn_geom_pair_filtered"].tolist()}
    # Parent-child (1, 2) is filtered out; explicit pair (0, 3) is retained.
    assert (1, 2) not in filtered
    assert (0, 3) in filtered
    assert (0, 1) in filtered

    # Mutate masks via rebuild_collision_pairs and confirm (1, 3) disappears while explicit (0, 3) remains.
    class _DummyOpt:
        disableflags = 0
        broadphase = 0

    class _DummyModel:
        nbody = 4
        opt = _DummyOpt()

    with wp.ScopedDevice("cpu"):
        dm = _DummyModel()
        dm.geom_bodyid = wp.array(geom_bodyid, dtype=wp.int32)
        dm.geom_type = wp.array(geom_type, dtype=wp.int32)
        dm.body_weldid = wp.array(body_weldid, dtype=wp.int32)
        dm.body_parentid = wp.array(body_parentid, dtype=wp.int32)
        dm.body_dofnum = wp.array(body_dofnum, dtype=wp.int32)
        dm.pair_geom1 = wp.array(pair_geom1, dtype=wp.int32)
        dm.pair_geom2 = wp.array(pair_geom2, dtype=wp.int32)
        dm.geom_contype = wp.array(contype, dtype=wp.int32)
        dm.geom_conaffinity = wp.array(conaffinity, dtype=wp.int32)
        dm.body_contype = wp.zeros(4, dtype=wp.int32)
        dm.body_conaffinity = wp.zeros(4, dtype=wp.int32)
        dm.nxn_geom_pair = wp.array(tables["nxn_geom_pair"], dtype=wp.vec2i)
        dm.nxn_geom_pair_filtered = wp.array(
            tables["nxn_geom_pair_filtered"], dtype=wp.vec2i
        )
        dm.nxn_pairid = wp.array(tables["nxn_pairid"], dtype=wp.vec2i)
        dm.nxn_pairid_filtered = wp.array(tables["nxn_pairid_filtered"], dtype=wp.vec2i)
        dm.geom_pair_type_count = tables["geom_pair_type_count"]

        new_contype = np.array([1, 2, 1, 4], dtype=np.int32)
        new_conaffinity = np.array([1, 2, 1, 4], dtype=np.int32)
        rebuild_collision_pairs(dm, new_contype, new_conaffinity)
        rebuilt = {tuple(p) for p in dm.nxn_geom_pair_filtered.numpy().tolist()}
        assert (1, 3) not in rebuilt
        assert (0, 3) in rebuilt


def test_compile_convex_mesh_hull_hexagonal_prism():
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    verts = np.vstack(
        [
            np.column_stack([ring, np.full(6, -0.5)]),
            np.column_stack([ring, np.full(6, 0.5)]),
        ]
    )
    hull = compile_convex_mesh_hull(verts)
    assert hull["vert"].shape == (12, 3)
    assert hull["has_graph"] is True
    # Hexagonal prism has 8 faces: 2 hexagons + 6 quads.
    assert hull["polynormal"].shape == (8, 3)
    assert sorted(hull["polyvertnum"].tolist()) == [4, 4, 4, 4, 4, 4, 6, 6]
    # Every vertex is incident to exactly 3 faces.
    np.testing.assert_array_equal(hull["polymapnum"], np.full(12, 3))
    # Every normal is unit length and points outward.
    norms = np.linalg.norm(hull["polynormal"], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
    for p in range(8):
        adr = int(hull["polyvertadr"][p])
        num = int(hull["polyvertnum"][p])
        pts = hull["vert"][hull["polyvert"][adr : adr + num]]
        assert float(np.dot(pts.mean(axis=0), hull["polynormal"][p])) > 0.0
