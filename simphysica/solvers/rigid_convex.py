# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Native rigid convex CCD scheduling, GJK dispatch and witness emission.

Adapted from MuJoCo-Warp 3.17 (see LICENSE.MuJoCo-Warp). Use the same
specialized occupancy-limited grid and scratch layout for the local EPA and
multicontact stages. Heightfield scenes retain the unmodified full driver.
"""

from functools import lru_cache

import warp as wp

from .contact_material import native_margin_gap, native_material
from .contact_math import contact_frame
from .convex_manifold import multicontact
from .primitive_contact_writer import write_contact
from .rigid_epa import _gjk_simplex_to_epa, epa_phase
from .rigid_gjk import gjk_phase
from .rigid_types import (
    MAX_EPAFACES,
    MAX_EPAHORIZON,
    DisableBit,
    Geom,
    GeomType,
    OverflowType,
    mat43,
    vec5,
)

# Occupancy floor of the CCD kernel, and device waves of its grid-stride launch.
_CCD_MIN_BLOCKS = 8
_CCD_OVERSUBSCRIBE_WAVES = 2


def _ccd_grid_size(kernel, naconmax, device):
    """A few device waves, capped at contact capacity; the kernel strides over pairs."""
    if device.is_cpu:
        return naconmax  # CPU block_dim is 1 and has no occupancy query
    block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
    return max(1, min(naconmax, _CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size))


def _pair_type_index(n, i, j):
    """Row-major upper-triangular index of a geom type pair, diagonal included."""
    i, j = min(i, j), max(i, j)
    return (i * (2 * n - i - 1)) // 2 + j


@wp.func
def _convex_geom(
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    geomtype: int,
    g: int,
    worldid: int,
) -> Geom:
    """World pose, size and hull arrays of one geom; margin and index are unset."""
    geom = Geom()
    geom.pos = geom_xpos_in[worldid, g]
    geom.rot = geom_xmat_in[worldid, g]
    geom.size = geom_size[worldid % geom_size.shape[0], g]
    geom.normal = wp.vec3(geom.rot[0, 2], geom.rot[1, 2], geom.rot[2, 2])
    if geomtype == GeomType.MESH:
        dataid = geom_dataid[worldid % geom_dataid.shape[0], g]
        geom.vertadr = wp.where(dataid >= 0, mesh_vertadr[dataid], -1)
        geom.vertnum = wp.where(dataid >= 0, mesh_vertnum[dataid], -1)
        geom.graphadr = wp.where(dataid >= 0, mesh_graphadr[dataid], -1)
        geom.mesh_polynum = wp.where(dataid >= 0, mesh_polynum[dataid], -1)
        geom.mesh_polyadr = wp.where(dataid >= 0, mesh_polyadr[dataid], -1)
        geom.vert = mesh_vert
        geom.graph = mesh_graph
        geom.mesh_polynormal = mesh_polynormal
        geom.mesh_polyvertadr = mesh_polyvertadr
        geom.mesh_polyvertnum = mesh_polyvertnum
        geom.mesh_polyvert = mesh_polyvert
        geom.mesh_polymapadr = mesh_polymapadr
        geom.mesh_polymapnum = mesh_polymapnum
        geom.mesh_polymap = mesh_polymap
    geom.index = -1
    geom.margin = 0.0
    return geom


@lru_cache(maxsize=None)
def ccd_kernel_builder(
    geomtype1: int,
    geomtype2: int,
    gjk_iterations: int,
    epa_iterations: int,
    use_multiccd: bool,
    geomgeomid: int,
    block_dim: int,
    warn_overflow: int,
):
    """Kernel builder for non-heightfield CCD collisions (no hfield args)."""

    # runs convex collision on a set of geom pairs to recover contact info (non-heightfield)
    # Compile occupancy queries and launches with the same block dimension.
    @wp.kernel(
        module="unique",
        module_options={"block_dim": block_dim},
        enable_backward=False,
        grid_stride=False,
        launch_bounds=(block_dim, _CCD_MIN_BLOCKS),
    )
    def ccd_kernel(
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_type: wp.array[int],
        geom_condim: wp.array[int],
        geom_dataid: wp.array2d[int],
        geom_priority: wp.array[int],
        geom_solmix: wp.array2d[float],
        geom_solref: wp.array2d[wp.vec2],
        geom_solimp: wp.array2d[vec5],
        geom_size: wp.array2d[wp.vec3],
        geom_friction: wp.array2d[wp.vec3],
        geom_margin: wp.array2d[float],
        geom_gap: wp.array2d[float],
        geom_adhesion: wp.array2d[float],
        mesh_vertadr: wp.array[int],
        mesh_vertnum: wp.array[int],
        mesh_graphadr: wp.array[int],
        mesh_vert: wp.array[wp.vec3],
        mesh_graph: wp.array[int],
        mesh_polynum: wp.array[int],
        mesh_polyadr: wp.array[int],
        mesh_polynormal: wp.array[wp.vec3],
        mesh_polyvertadr: wp.array[int],
        mesh_polyvertnum: wp.array[int],
        mesh_polyvert: wp.array[int],
        mesh_polymapadr: wp.array[int],
        mesh_polymapnum: wp.array[int],
        mesh_polymap: wp.array[int],
        pair_dim: wp.array[int],
        pair_solref: wp.array2d[wp.vec2],
        pair_solreffriction: wp.array2d[wp.vec2],
        pair_solimp: wp.array2d[vec5],
        pair_margin: wp.array2d[float],
        pair_gap: wp.array2d[float],
        pair_adhesion: wp.array2d[float],
        pair_friction: wp.array2d[vec5],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xmat_in: wp.array2d[wp.mat33],
        naconmax_in: int,
        naccdmax_in: int,
        ncollision_in: wp.array[int],
        # In:
        grid_stride_in: int,
        collision_pair_in: wp.array[wp.vec2i],
        collision_pairid_in: wp.array[wp.vec2i],
        collision_worldid_in: wp.array[int],
        epa_vert_in: wp.array2d[wp.vec3],
        epa_vert_index_in: wp.array2d[int],
        epa_face_in: wp.array2d[int],
        epa_pr_in: wp.array2d[wp.vec3],
        epa_norm2_in: wp.array2d[float],
        epa_horizon_in: wp.array2d[int],
        multiccd_polygon_in: wp.array2d[wp.vec3],
        multiccd_clipped_in: wp.array2d[wp.vec3],
        multiccd_pnormal_in: wp.array2d[wp.vec3],
        multiccd_pdist_in: wp.array2d[float],
        multiccd_idx1_in: wp.array2d[int],
        multiccd_idx2_in: wp.array2d[int],
        multiccd_n1_in: wp.array2d[wp.vec3],
        multiccd_n2_in: wp.array2d[wp.vec3],
        multiccd_endvert_in: wp.array2d[wp.vec3],
        multiccd_face1_in: wp.array2d[wp.vec3],
        multiccd_face2_in: wp.array2d[wp.vec3],
        nccd_in: wp.array[int],
        # Data out:
        contact_dist_out: wp.array[float],
        contact_pos_out: wp.array[wp.vec3],
        contact_frame_out: wp.array[wp.mat33],
        contact_includemargin_out: wp.array[float],
        contact_friction_out: wp.array[vec5],
        contact_solref_out: wp.array[wp.vec2],
        contact_solreffriction_out: wp.array[wp.vec2],
        contact_solimp_out: wp.array[vec5],
        contact_dim_out: wp.array[int],
        contact_geom_out: wp.array[wp.vec2i],
        contact_efc_address_out: wp.array2d[int],
        contact_worldid_out: wp.array[int],
        contact_type_out: wp.array[int],
        contact_geomcollisionid_out: wp.array[int],
        contact_adhesion_out: wp.array[float],
        nacon_out: wp.array[int],
        # Data out:
        overflow_out: wp.array[int],
    ):
        tid = wp.tid()
        for collisionid in range(
            tid, wp.min(ncollision_in[0], naconmax_in), grid_stride_in
        ):
            geoms = collision_pair_in[collisionid]
            g1 = geoms[0]
            g2 = geoms[1]

            if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
                continue

            worldid = collision_worldid_in[collisionid]
            pairid = collision_pairid_in[collisionid]
            margin, gap = native_margin_gap(
                geom_margin, geom_gap, pair_margin, pair_gap, geoms, pairid[0], worldid
            )
            geom1 = _convex_geom(
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geomtype1,
                geoms[0],
                worldid,
            )
            geom2 = _convex_geom(
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geomtype2,
                geoms[1],
                worldid,
            )
            geom1.margin = margin
            geom2.margin = margin
            tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
            is_collision_sensor = pairid[1] >= 0
            if is_collision_sensor:
                cutoff = 1.0e32
            else:
                cutoff = gap
            # Shift origin to geom1 position for translation invariance with numerical precision.
            origin = geom1.pos
            geom1.pos = wp.vec3(0.0)
            geom2.pos = geom2.pos - origin
            needs_epa, dist, ncollision, w1, w2, gjk_result, geom1, geom2 = gjk_phase(
                tolerance,
                cutoff,
                gjk_iterations,
                geom1,
                geom2,
                geomtype1,
                geomtype2,
                geom1.pos,
                geom2.pos,
            )

            ccdid = int(-1)
            multiccd_idx = int(-1)

            if needs_epa:
                ccdid = wp.atomic_add(
                    nccd_in, geomgeomid, 1
                )  # kernel_analyzer: ignore[atomic]
                if ccdid >= naccdmax_in:
                    if wp.static(bool(warn_overflow & OverflowType.CCD)):
                        wp.printf(
                            "CCD overflow - please increase naccdmax beyond %u\n"
                            "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.CCD (or = 0 for all)\n",
                            naccdmax_in,
                        )
                    wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
                    continue
                dist, ncollision, w1, w2, multiccd_idx = epa_phase(
                    tolerance,
                    epa_iterations,
                    gjk_result,
                    geom1,
                    geom2,
                    geomtype1,
                    geomtype2,
                    epa_vert_in[ccdid],
                    epa_vert_index_in[ccdid],
                    epa_face_in[ccdid],
                    epa_pr_in[ccdid],
                    epa_norm2_in[ccdid],
                    epa_horizon_in[ccdid],
                    wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
                    worldid,
                    overflow_out,
                )

            if dist >= gap and not is_collision_sensor:
                continue

            # CCD operates on margin-inflated shapes (support() inflates each geom by
            # 0.5 * margin).  The returned dist is therefore relative to the inflated
            # geometry.  Correct back to the true surface-to-surface distance so that
            # the constraint pipeline (pos = dist - includemargin) works consistently
            # with the primitive narrowphase, which reports un-inflated distances.
            dist += margin

            witness1 = mat43()
            witness2 = mat43()
            dists = wp.vec4()
            witness1[0] = w1
            witness2[0] = w2

            has_face1 = wp.static(
                geomtype1 == GeomType.BOX
                or geomtype1 == GeomType.MESH
                or geomtype1 == GeomType.CYLINDER
            )
            has_face2 = wp.static(
                geomtype2 == GeomType.BOX
                or geomtype2 == GeomType.MESH
                or geomtype2 == GeomType.CYLINDER
            )
            has_edge1 = wp.static(geomtype1 == GeomType.CAPSULE)
            has_edge2 = wp.static(geomtype2 == GeomType.CAPSULE)
            if wp.static(
                (geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX)
                or (
                    use_multiccd
                    and (
                        (has_face1 and has_face2)
                        or (has_edge1 and has_face2)
                        or (has_face1 and has_edge2)
                    )
                )
            ):
                if not needs_epa and dist < margin and gjk_result.dim > 0:
                    ccdid = wp.atomic_add(
                        nccd_in, geomgeomid, 1
                    )  # kernel_analyzer: ignore[atomic]
                    if ccdid >= naccdmax_in:
                        if wp.static(bool(warn_overflow & OverflowType.CCD)):
                            wp.printf(
                                "CCD overflow - please increase naccdmax beyond %u\n"
                                "To disable the print warning: m.opt.warn_overflow &= ~OverflowType.CCD (or = 0 for all)\n",
                                naccdmax_in,
                            )
                        wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
                        continue
                    multiccd_idx = _gjk_simplex_to_epa(
                        gjk_result,
                        epa_vert_in[ccdid],
                        epa_vert_index_in[ccdid],
                        epa_face_in[ccdid],
                    )

                if wp.static(geomtype1 == GeomType.MESH):
                    # verify that geom1 mesh data is present for multicontact
                    if geom1.mesh_polyadr < 0:
                        multiccd_idx = -1

                if wp.static(geomtype2 == GeomType.MESH):
                    # verify that geom2 mesh data is present for multicontact
                    if geom2.mesh_polyadr < 0:
                        multiccd_idx = -1

                dists = wp.vec4()
                if multiccd_idx > -1:
                    ncollision, witness1, witness2, dists = multicontact(
                        multiccd_polygon_in[ccdid],
                        multiccd_clipped_in[ccdid],
                        multiccd_pnormal_in[ccdid],
                        multiccd_pdist_in[ccdid],
                        multiccd_idx1_in[ccdid],
                        multiccd_idx2_in[ccdid],
                        multiccd_n1_in[ccdid],
                        multiccd_n2_in[ccdid],
                        multiccd_endvert_in[ccdid],
                        multiccd_face1_in[ccdid],
                        multiccd_face2_in[ccdid],
                        epa_vert_in[ccdid],
                        epa_vert_index_in[ccdid],
                        epa_face_in[ccdid, multiccd_idx],
                        w1,
                        w2,
                        geom1,
                        geom2,
                        geomtype1,
                        geomtype2,
                    )

                    # multicontact clipping may produce 0 contacts; fall back to the
                    # single EPA witness pair
                    if ncollision < 1:
                        ncollision = 1
                        witness1[0] = w1
                        witness2[0] = w2

            condim, friction, solref, solreffriction, solimp, adhesion = (
                native_material(
                    geom_condim,
                    geom_priority,
                    geom_solmix,
                    geom_solref,
                    geom_solimp,
                    geom_friction,
                    geom_adhesion,
                    pair_dim,
                    pair_solref,
                    pair_solreffriction,
                    pair_solimp,
                    pair_adhesion,
                    pair_friction,
                    geoms,
                    pairid[0],
                    worldid,
                )
            )
            # When shapes overlap (dist <= margin, i.e. inflated dist <= 0), witness1 has crossed
            # past witness2, so witness1 - witness2 points from geom[0] to geom[1].
            # When shapes are separated in the gap band (dist > margin, i.e. inflated dist > 0),
            # witness1 is on geom[0] and witness2 is on geom[1], so witness2 - witness1 points
            # from geom[0] to geom[1].
            if dist <= margin:
                frame = contact_frame(witness1[0] - witness2[0])
            else:
                frame = contact_frame(witness2[0] - witness1[0])

            for i in range(ncollision):
                write_contact(
                    naconmax_in,
                    i,
                    dists[i] + margin if ncollision > 1 else dist,
                    0.5 * (witness1[i] + witness2[i]) + origin,
                    frame,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    adhesion,
                    geoms,
                    pairid,
                    worldid,
                    contact_dist_out,
                    contact_pos_out,
                    contact_frame_out,
                    contact_includemargin_out,
                    contact_friction_out,
                    contact_solref_out,
                    contact_solreffriction_out,
                    contact_solimp_out,
                    contact_dim_out,
                    contact_geom_out,
                    contact_efc_address_out,
                    contact_worldid_out,
                    contact_type_out,
                    contact_geomcollisionid_out,
                    contact_adhesion_out,
                    nacon_out,
                )

    return ccd_kernel


def convex_narrowphase(m, d, ctx, collision_table):
    """Execute the supplied convex pair table only; analytic siblings run separately."""

    def _pair_count(p1, p2):
        idx = _pair_type_index(len(GeomType), p1, p2)
        return m.geom_pair_type_count[idx], idx

    ncollision = sum(_pair_count(g[0].value, g[1].value)[0] for g in collision_table)
    # no convex collisions, early return

    if ncollision == 0:
        return

    # compute npolygonmax and nmeshdegmax given the geom pairs for the model
    nboxbox, _ = _pair_count(GeomType.BOX.value, GeomType.BOX.value)
    if (GeomType.BOX, GeomType.BOX) not in collision_table:
        nboxbox = 0
    nboxmesh, _ = _pair_count(GeomType.BOX.value, GeomType.MESH.value)
    nmeshmesh, _ = _pair_count(GeomType.MESH.value, GeomType.MESH.value)
    ncylcyl, _ = _pair_count(GeomType.CYLINDER.value, GeomType.CYLINDER.value)
    ncylbox, _ = _pair_count(GeomType.CYLINDER.value, GeomType.BOX.value)
    ncylmesh, _ = _pair_count(GeomType.CYLINDER.value, GeomType.MESH.value)
    ncapcyl, _ = _pair_count(GeomType.CAPSULE.value, GeomType.CYLINDER.value)
    ncapmesh, _ = _pair_count(GeomType.CAPSULE.value, GeomType.MESH.value)

    epa_iterations = 16 if nboxbox == ncollision else m.opt.ccd_iterations

    # set to true to enable multiccd
    use_multiccd = (m.opt.disableflags & DisableBit.MULTICCD) == 0

    # note: box<->box multicontact is independent of the use_multiccd flag
    # need at least 4 (square sides) if there's a box collision needing multiccd
    npolygonmax = 4 if nboxbox > 0 else 0
    nmeshdegmax = 3 if nboxbox > 0 else 0

    # need to allocate more memory if there are cylinders or meshes
    if use_multiccd and ncylcyl + ncylbox + ncylmesh + ncapcyl > 0:
        npolygonmax = max(m.npolygonmax, 16)
        nmeshdegmax = max(m.nmeshdegmax, 3)
    elif use_multiccd and nmeshmesh + nboxmesh + ncapmesh > 0:
        minval = 4 if nboxmesh else npolygonmax
        npolygonmax = max(m.npolygonmax, minval)
        nmeshdegmax = max(m.nmeshdegmax, 3)

    # ccd collider count
    nccd = wp.zeros(len(GeomType) * (len(GeomType) + 1) // 2, dtype=int)

    # epa_vert: vertices in EPA polytope
    epa_vert = wp.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=wp.vec3)
    # epa_vert_index: vertex indices in EPA polytope
    epa_vert_index = wp.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=int)
    # epa_face: faces of polytope represented by three indices
    epa_face = wp.empty(
        shape=(d.naccdmax, 6 + MAX_EPAFACES * epa_iterations), dtype=int
    )
    # epa_pr: projection of origin on polytope faces
    epa_pr = wp.empty(
        shape=(d.naccdmax, 6 + MAX_EPAFACES * epa_iterations), dtype=wp.vec3
    )
    # epa_norm2: epa_pr * epa_pr
    epa_norm2 = wp.empty(
        shape=(d.naccdmax, 6 + MAX_EPAFACES * epa_iterations), dtype=float
    )
    # epa_horizon: index pair (i j) of edges on horizon
    epa_horizon = wp.empty(shape=(d.naccdmax, MAX_EPAHORIZON), dtype=int)

    # Contact outputs
    contact_outputs = [
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.contact.geomcollisionid,
        d.contact.adhesion,
        d.nacon,
    ]
    # Allocate multiccd arrays only for non-heightfield collisions
    # multiccd_polygon: clipped contact surface
    multiccd_polygon = wp.empty(shape=(d.naccdmax, 2 * npolygonmax), dtype=wp.vec3)
    # multiccd_clipped: clipped contact surface (intermediate)
    multiccd_clipped = wp.empty(shape=(d.naccdmax, 2 * npolygonmax), dtype=wp.vec3)
    # multiccd_pnormal: plane normal of clipping polygon
    multiccd_pnormal = wp.empty(shape=(d.naccdmax, npolygonmax), dtype=wp.vec3)
    # multiccd_pdist: plane distance of clipping polygon
    multiccd_pdist = wp.empty(shape=(d.naccdmax, npolygonmax), dtype=float)
    # multiccd_idx1: list of normal index candidates for Geom 1
    multiccd_idx1 = wp.empty(shape=(d.naccdmax, nmeshdegmax), dtype=int)
    # multiccd_idx2: list of normal index candidates for Geom 2
    multiccd_idx2 = wp.empty(shape=(d.naccdmax, nmeshdegmax), dtype=int)
    # multiccd_n1: list of normal candidates for Geom 1
    multiccd_n1 = wp.empty(shape=(d.naccdmax, nmeshdegmax), dtype=wp.vec3)
    # multiccd_n2: list of normal candidates for Geom 1
    multiccd_n2 = wp.empty(shape=(d.naccdmax, nmeshdegmax), dtype=wp.vec3)
    # multiccd_endvert: list of edge vertices candidates
    multiccd_endvert = wp.empty(shape=(d.naccdmax, nmeshdegmax), dtype=wp.vec3)
    # multiccd_face1: contact face
    multiccd_face1 = wp.empty(shape=(d.naccdmax, npolygonmax), dtype=wp.vec3)
    # multiccd_face2: contact face
    multiccd_face2 = wp.empty(shape=(d.naccdmax, npolygonmax), dtype=wp.vec3)

    # Launch non-heightfield collision kernels (no hfield args, 78 args total)
    for geom_pair in collision_table:
        g1 = geom_pair[0].value
        g2 = geom_pair[1].value
        count, geomgeomid = _pair_count(g1, g2)
        if g1 != GeomType.HFIELD and g2 != GeomType.HFIELD and count:
            ccd_k = ccd_kernel_builder(
                g1,
                g2,
                m.opt.ccd_iterations,
                epa_iterations,
                use_multiccd,
                geomgeomid,
                m.block_dim.convex_ccd,
                int(m.opt.warn_overflow),
            )
            ccd_grid = _ccd_grid_size(ccd_k, d.naconmax, d.ncollision.device)
            wp.launch(
                ccd_k,
                dim=ccd_grid,
                block_dim=m.block_dim.convex_ccd,
                inputs=[
                    m.opt.ccd_tolerance,
                    m.geom_type,
                    m.geom_condim,
                    m.geom_dataid,
                    m.geom_priority,
                    m.geom_solmix,
                    m.geom_solref,
                    m.geom_solimp,
                    m.geom_size,
                    m.geom_friction,
                    m.geom_margin,
                    m.geom_gap,
                    m.geom_adhesion,
                    m.mesh_vertadr,
                    m.mesh_vertnum,
                    m.mesh_graphadr,
                    m.mesh_vert,
                    m.mesh_graph,
                    m.mesh_polynum,
                    m.mesh_polyadr,
                    m.mesh_polynormal,
                    m.mesh_polyvertadr,
                    m.mesh_polyvertnum,
                    m.mesh_polyvert,
                    m.mesh_polymapadr,
                    m.mesh_polymapnum,
                    m.mesh_polymap,
                    m.pair_dim,
                    m.pair_solref,
                    m.pair_solreffriction,
                    m.pair_solimp,
                    m.pair_margin,
                    m.pair_gap,
                    m.pair_adhesion,
                    m.pair_friction,
                    d.geom_xpos,
                    d.geom_xmat,
                    d.naconmax,
                    d.naccdmax,
                    d.ncollision,
                    ccd_grid,
                    ctx.collision_pair,
                    ctx.collision_pairid,
                    ctx.collision_worldid,
                    epa_vert,
                    epa_vert_index,
                    epa_face,
                    epa_pr,
                    epa_norm2,
                    epa_horizon,
                    multiccd_polygon,
                    multiccd_clipped,
                    multiccd_pnormal,
                    multiccd_pdist,
                    multiccd_idx1,
                    multiccd_idx2,
                    multiccd_n1,
                    multiccd_n2,
                    multiccd_endvert,
                    multiccd_face1,
                    multiccd_face2,
                    nccd,
                ],
                outputs=contact_outputs + [d.overflow],
            )
