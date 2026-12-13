# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Kinematic-tree mass-matrix topology and convex-hull compilation on the host."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

from .rigid_types import (
    M_BLOCK_DENSE_MAX,
    M_BLOCK_SCALAR_MAX,
    Q_LD_BLOCK_COMPACT,
    Q_LD_BLOCK_SPARSE,
    TILE_SIZE_JTDAJ_DENSE,
    SolverType,
)

TILE_SIZE_JTDAJ_SPARSE = 16


@dataclasses.dataclass
class TileSet:
    """Block-diagonal tile group for dense/scalar mass-matrix factorization."""

    adr: wp.array
    size: int
    elemid: wp.array | None = None


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def padded_sizes(
    nv: int,
    njmax: int,
    *,
    is_sparse: bool,
    solver_type: int,
) -> tuple[int, int]:
    """Return `(njmax_pad, nv_pad)` aligned to dense/sparse Cholesky tiles."""
    tile_size = TILE_SIZE_JTDAJ_SPARSE if is_sparse else TILE_SIZE_JTDAJ_DENSE
    augment = int(solver_type) == int(SolverType.NEWTON) and nv > 32
    njmax_pad = _round_up(njmax, tile_size)
    nv_pad = (
        _round_up(nv + int(augment), tile_size)
        if (is_sparse or nv > 32)
        else _round_up(nv, 4)
    )
    return njmax_pad, nv_pad


def build_csr_mass_pattern(
    nv: int,
    dof_parentid: np.ndarray,
    dof_simple: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build lower-triangular CSR pattern `(M_rowadr, M_rownnz, M_colind)` of M."""
    rowadr = np.zeros(nv, dtype=np.int32)
    rownnz = np.zeros(nv, dtype=np.int32)
    cols: list[int] = []
    for i in range(nv):
        rowadr[i] = len(cols)
        if dof_simple is not None and dof_simple[i]:
            row = [i]
        else:
            row = []
            j = i
            while j >= 0:
                row.append(j)
                j = int(dof_parentid[j])
            row.reverse()
        cols.extend(row)
        rownnz[i] = len(row)
    colind = np.asarray(cols, dtype=np.int32)
    return rowadr, rownnz, colind


def compute_m_block_layout(
    nv: int,
    tree_dofadr: np.ndarray,
    tree_dofnum: np.ndarray,
    M_rowadr: np.ndarray,
    M_rownnz: np.ndarray,
) -> dict[str, Any]:
    """Classify each kinematic tree block as compact/scalar, dense-tile, or sparse LDL."""
    dof_adr = np.full(nv, Q_LD_BLOCK_SPARSE, dtype=np.int32)
    scalar_tiles: dict[int, list[int]] = {}
    gather_tiles: dict[int, list[int]] = {}
    off = 0
    for start_raw, size_raw in zip(tree_dofadr, tree_dofnum):
        start, size = int(start_raw), int(size_raw)
        if size <= 0:
            continue
        last = start + size - 1
        madr = int(M_rowadr[start])
        nnz = int(M_rowadr[last] + M_rownnz[last] - madr)
        compact = nnz == size
        triangular = nnz == size * (size + 1) // 2
        if size <= M_BLOCK_SCALAR_MAX and (compact or triangular):
            scalar_tiles.setdefault(size, []).append(start)
            if compact:
                dof_adr[start : start + size] = Q_LD_BLOCK_COMPACT
            else:
                dof_adr[start : start + size] = off
                off += size * size
        elif size <= M_BLOCK_DENSE_MAX:
            gather_tiles.setdefault(size, []).append(start)
            dof_adr[start : start + size] = off
            off += size * size
    for starts in scalar_tiles.values():
        starts.sort(key=lambda s: dof_adr[s] >= 0)
    return {
        "total": off,
        "dof_adr": dof_adr,
        "scalar_tiles": scalar_tiles,
        "gather_tiles": gather_tiles,
        "has_sparse": bool(np.any(dof_adr == Q_LD_BLOCK_SPARSE)),
    }


def build_tree_topology(
    *,
    nbody: int,
    nv: int,
    body_parentid: np.ndarray,
    body_dofadr: np.ndarray,
    body_dofnum: np.ndarray,
    dof_parentid: np.ndarray,
    tree_dofadr: np.ndarray,
    tree_dofnum: np.ndarray,
    solver_type: int,
    is_sparse: bool | None = None,
    dof_simple: np.ndarray | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Precompute tree traversal, CSR mass-matrix, LDLT, and tile indices."""
    sparse = (nv > 32) if is_sparse is None else bool(is_sparse)
    _, nv_pad = padded_sizes(nv, 0, is_sparse=sparse, solver_type=solver_type)

    M_rowadr, M_rownnz, M_colind = build_csr_mass_pattern(
        nv, dof_parentid, dof_simple=dof_simple
    )
    nC = int(M_colind.size)

    # Body ids grouped by depth level.
    bodies: dict[int, list[int]] = {}
    body_depth = np.full(nbody, -1, dtype=np.int32)
    for i in range(nbody):
        body_depth[i] = 0 if i == 0 else body_depth[int(body_parentid[i])] + 1
        bodies.setdefault(int(body_depth[i]), []).append(i)

    body_subtreenum = np.ones(nbody, dtype=np.int32)
    for i in range(nbody - 1, 0, -1):
        body_subtreenum[int(body_parentid[i])] += body_subtreenum[i]

    body_isdofancestor = np.zeros((nbody, nv_pad), dtype=np.int32)
    for bodyid in range(nbody):
        b = bodyid
        while b > 0 and body_dofnum[b] == 0:
            b = int(body_parentid[b])
        if body_dofnum[b] == 0:
            continue
        dofid = int(body_dofadr[b] + body_dofnum[b] - 1)
        while dofid >= 0:
            body_isdofancestor[bodyid, dofid] = 1
            dofid = int(dof_parentid[dofid])

    layout = compute_m_block_layout(nv, tree_dofadr, tree_dofnum, M_rowadr, M_rownnz)
    qLD_block_total = int(layout["total"])
    qLD_block_adr = layout["dof_adr"]

    sparse_updates: dict[int, list[tuple[int, int, int]]] = {}
    dof_depth = np.full(nv, -1, dtype=np.int32)
    for k in range(nv):
        if M_rownnz[k] == 1:
            continue
        parent_k = int(dof_parentid[k])
        dof_depth[k] = 0 if parent_k < 0 else dof_depth[parent_k] + 1
        if qLD_block_adr[k] != Q_LD_BLOCK_SPARSE:
            continue
        i = parent_k
        diag_k = int(M_rowadr[k] + M_rownnz[k] - 1)
        madr_ki = diag_k - 1
        while i > -1:
            sparse_updates.setdefault(int(dof_depth[i]), []).append((i, k, madr_ki))
            i = int(dof_parentid[i])
            madr_ki -= 1

    M_fullm_i: list[int] = []
    M_fullm_j: list[int] = []
    for i in range(nv):
        j = i
        while j > -1:
            M_fullm_i.append(i)
            M_fullm_j.append(j)
            j = int(dof_parentid[j])

    M_elemid = np.full((nv, nv), -1, dtype=np.int32)
    M_hinit_i = np.zeros(nC, dtype=np.int32)
    for i in range(nv):
        radr = int(M_rowadr[i])
        rnnz = int(M_rownnz[i])
        for k in range(rnnz):
            madr = radr + k
            col = int(M_colind[madr])
            M_elemid[i, col] = madr
            M_hinit_i[madr] = i

    row_elements: list[list[tuple[int, int]]] = [[] for _ in range(nv)]
    for i in range(nv):
        radr = int(M_rowadr[i])
        rnnz = int(M_rownnz[i])
        for k in range(rnnz):
            madr = radr + k
            col = int(M_colind[madr])
            row_elements[i].append((col, madr))
            if i != col:
                row_elements[col].append((i, madr))

    M_mulm_rowadr = [0]
    M_mulm_col: list[int] = []
    M_mulm_madr: list[int] = []
    for i in range(nv):
        for col, madr in row_elements[i]:
            M_mulm_col.append(col)
            M_mulm_madr.append(madr)
        M_mulm_rowadr.append(len(M_mulm_col))

    dof_tri_row, dof_tri_col = np.triu_indices(nv)

    with wp.ScopedDevice(device):
        body_tree = tuple(
            wp.array(bodies[lvl], dtype=wp.int32) for lvl in sorted(bodies)
        )
        scalar_tiles = [
            TileSet(
                adr=wp.array(layout["scalar_tiles"][sz], dtype=wp.int32),
                size=sz,
                elemid=wp.empty(0, dtype=wp.int32),
            )
            for sz in sorted(layout["scalar_tiles"])
        ]
        gather_tiles = []
        for sz in sorted(layout["gather_tiles"]):
            starts = np.asarray(layout["gather_tiles"][sz], dtype=np.int32)
            dofs = starts[:, None] + np.arange(sz, dtype=np.int32)[None, :]
            gi = dofs[:, :, None]
            gj = dofs[:, None, :]
            elemid = M_elemid[np.maximum(gi, gj), np.minimum(gi, gj)]
            elemid = np.where(elemid >= 0, elemid, nC).astype(np.int32)
            gather_tiles.append(
                TileSet(
                    adr=wp.array(starts, dtype=wp.int32),
                    size=sz,
                    elemid=wp.array(elemid.reshape(-1), dtype=wp.int32),
                )
            )
        M_tiles = tuple(scalar_tiles + gather_tiles)
        qLD_updates = tuple(
            wp.array(sparse_updates[lvl], dtype=wp.vec3i)
            for lvl in sorted(sparse_updates)
        )

        return {
            "is_sparse": sparse,
            "nv_pad": nv_pad,
            "nC": nC,
            "body_tree": body_tree,
            "body_subtreenum": wp.array(body_subtreenum, dtype=wp.int32),
            "body_isdofancestor": wp.array(body_isdofancestor, dtype=wp.int32),
            "M_rowadr": wp.array(M_rowadr, dtype=wp.int32),
            "M_rownnz": wp.array(M_rownnz, dtype=wp.int32),
            "M_colind": wp.array(M_colind, dtype=wp.int32),
            "M_fullm_i": wp.array(
                np.asarray(M_fullm_i, dtype=np.int32), dtype=wp.int32
            ),
            "M_fullm_j": wp.array(
                np.asarray(M_fullm_j, dtype=np.int32), dtype=wp.int32
            ),
            "M_elemid": wp.array(M_elemid, dtype=wp.int32),
            "M_hinit_i": wp.array(M_hinit_i, dtype=wp.int32),
            "M_mulm_rowadr": wp.array(
                np.asarray(M_mulm_rowadr, dtype=np.int32), dtype=wp.int32
            ),
            "M_mulm_col": wp.array(
                np.asarray(M_mulm_col, dtype=np.int32), dtype=wp.int32
            ),
            "M_mulm_madr": wp.array(
                np.asarray(M_mulm_madr, dtype=np.int32), dtype=wp.int32
            ),
            "qLD_block_total": qLD_block_total,
            "qLD_block_adr": wp.array(qLD_block_adr, dtype=wp.int32),
            "M_tiles": M_tiles,
            "qLD_updates": qLD_updates,
            "dof_tri_row": wp.array(
                dof_tri_row.astype(np.int32, copy=False), dtype=wp.int32
            ),
            "dof_tri_col": wp.array(
                dof_tri_col.astype(np.int32, copy=False), dtype=wp.int32
            ),
        }


def compile_convex_mesh_hull(
    vertices: np.ndarray,
    *,
    coplanar_cos_tol: float = 0.999998,
) -> dict[str, Any]:
    """Compile hull vertices, hillclimb adjacency graph, and coplanar face polygons."""
    pts = np.asarray(vertices, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError("Mesh vertices must be a non-empty (N, 3) array")

    vmin = pts.min(axis=0)
    vmax = pts.max(axis=0)
    aabb_center = (0.5 * (vmin + vmax)).astype(np.float32)
    aabb_half = (0.5 * (vmax - vmin)).astype(np.float32)
    rbound = float(np.linalg.norm(pts, axis=1).max())

    if pts.shape[0] < 4:
        return {
            "vert": pts.astype(np.float32),
            "graph": np.zeros(0, dtype=np.int32),
            "has_graph": False,
            "polynormal": np.zeros((0, 3), dtype=np.float32),
            "polyvertadr": np.zeros(0, dtype=np.int32),
            "polyvertnum": np.zeros(0, dtype=np.int32),
            "polyvert": np.zeros(0, dtype=np.int32),
            "polymapadr": np.zeros(pts.shape[0], dtype=np.int32),
            "polymapnum": np.zeros(pts.shape[0], dtype=np.int32),
            "polymap": np.zeros(0, dtype=np.int32),
            "aabb_center": aabb_center,
            "aabb_half": aabb_half,
            "rbound": rbound,
        }

    hull = ConvexHull(pts)
    hull_verts_global = np.unique(hull.simplices.ravel())
    global_to_local = {int(g): idx for idx, g in enumerate(hull_verts_global)}
    vert = pts[hull_verts_global].astype(np.float32)
    numvert = len(vert)
    center = vert.mean(axis=0).astype(np.float64)

    # Orient every hull triangle outward and collect unit normals + plane offsets.
    tris: list[tuple[int, int, int]] = []
    tri_normals: list[np.ndarray] = []
    tri_offsets: list[float] = []
    for simplex in hull.simplices:
        i0, i1, i2 = (global_to_local[int(v)] for v in simplex)
        p0, p1, p2 = (
            pts[hull_verts_global[i0]],
            pts[hull_verts_global[i1]],
            pts[hull_verts_global[i2]],
        )
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm <= 1e-12:
            continue
        n = n / norm
        if float(np.dot(n, p0 - center)) < 0.0:
            i1, i2 = i2, i1
            n = -n
        tris.append((i0, i1, i2))
        tri_normals.append(n)
        tri_offsets.append(float(np.dot(n, p0)))

    # Build vertex adjacency graph for GJK hillclimb.
    adj: list[set[int]] = [set() for _ in range(numvert)]
    for i0, i1, i2 in tris:
        adj[i0].update((i1, i2))
        adj[i1].update((i0, i2))
        adj[i2].update((i0, i1))

    vert_edgeadr = np.zeros(numvert, dtype=np.int32)
    edge_localid: list[int] = []
    for v in range(numvert):
        vert_edgeadr[v] = len(edge_localid)
        edge_localid.extend(sorted(adj[v]))
        edge_localid.append(-1)
    graph = np.concatenate(
        [
            np.array([numvert, len(tris)], dtype=np.int32),
            vert_edgeadr,
            np.arange(numvert, dtype=np.int32),
            np.asarray(edge_localid, dtype=np.int32),
        ]
    )

    # Merge coplanar adjacent triangles into convex polygons (CCW around normal).
    tri_adj: dict[tuple[int, int], list[int]] = {}
    for tidx, (i0, i1, i2) in enumerate(tris):
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            tri_adj.setdefault(key, []).append(tidx)

    visited = [False] * len(tris)
    polynormals: list[np.ndarray] = []
    polyvert_lists: list[list[int]] = []
    for start in range(len(tris)):
        if visited[start]:
            continue
        visited[start] = True
        ref_n = tri_normals[start]
        ref_d = tri_offsets[start]
        stack = [start]
        group = [start]
        while stack:
            cur = stack.pop()
            i0, i1, i2 = tris[cur]
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                key = (a, b) if a < b else (b, a)
                for nb in tri_adj.get(key, ()):
                    if visited[nb]:
                        continue
                    if (
                        float(np.dot(ref_n, tri_normals[nb])) >= coplanar_cos_tol
                        and abs(tri_offsets[nb] - ref_d) <= 1e-5
                    ):
                        visited[nb] = True
                        stack.append(nb)
                        group.append(nb)
        # Collect boundary directed edges (appear once in the merged group).
        directed: dict[tuple[int, int], int] = {}
        for t in group:
            i0, i1, i2 = tris[t]
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                if (b, a) in directed:
                    del directed[(b, a)]
                else:
                    directed[(a, b)] = 1
        next_v = {a: b for a, b in directed}
        if not next_v:
            continue
        v0 = next(iter(next_v))
        ring = [v0]
        cur_v = next_v[v0]
        while cur_v != v0 and len(ring) <= numvert:
            ring.append(cur_v)
            cur_v = next_v.get(cur_v, v0)
        if len(ring) >= 3:
            polynormals.append(ref_n.astype(np.float32))
            polyvert_lists.append(ring)

    npoly = len(polyvert_lists)
    polynormal = (
        np.asarray(polynormals, dtype=np.float32)
        if npoly > 0
        else np.zeros((0, 3), dtype=np.float32)
    )
    polyvertadr = np.zeros(npoly, dtype=np.int32)
    polyvertnum = np.zeros(npoly, dtype=np.int32)
    polyvert_flat: list[int] = []
    vert_polys: list[list[int]] = [[] for _ in range(numvert)]
    for pidx, ring in enumerate(polyvert_lists):
        polyvertadr[pidx] = len(polyvert_flat)
        polyvertnum[pidx] = len(ring)
        polyvert_flat.extend(ring)
        for v in ring:
            vert_polys[v].append(pidx)

    polymapadr = np.zeros(numvert, dtype=np.int32)
    polymapnum = np.zeros(numvert, dtype=np.int32)
    polymap_flat: list[int] = []
    for v in range(numvert):
        polymapadr[v] = len(polymap_flat)
        polymapnum[v] = len(vert_polys[v])
        polymap_flat.extend(vert_polys[v])

    return {
        "vert": vert,
        "graph": graph,
        "has_graph": numvert >= 10,
        "polynormal": polynormal,
        "polyvertadr": polyvertadr,
        "polyvertnum": polyvertnum,
        "polyvert": np.asarray(polyvert_flat, dtype=np.int32),
        "polymapadr": polymapadr,
        "polymapnum": polymapnum,
        "polymap": np.asarray(polymap_flat, dtype=np.int32),
        "aabb_center": aabb_center,
        "aabb_half": aabb_half,
        "rbound": rbound,
    }
