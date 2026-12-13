# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Specialized Warp dispatch for the local primitive contact stage.

the rigid solver geometry view and callback ABI are retained; materials
are resolved exactly once from the live native model fields by the solver.
See LICENSE.MuJoCo-Warp for the compatibility reference.
"""

from functools import lru_cache

import warp as wp

from .contact_material import native_contact_params
from .rigid_convex import _convex_geom
from .rigid_types import vec5


@lru_cache(maxsize=None)
def make_kernel(pairs, callbacks):
    @wp.kernel(module="unique", enable_backward=False)
    def primitive_narrowphase(
        # Model:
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
        ncollision_in: wp.array[int],
        # In:
        collision_pair_in: wp.array[wp.vec2i],
        collision_pairid_in: wp.array[wp.vec2i],
        collision_worldid_in: wp.array[int],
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
    ):
        tid = wp.tid()

        if tid >= ncollision_in[0]:
            return

        geoms = collision_pair_in[tid]
        worldid = collision_worldid_in[tid]

        margin, gap, condim, friction, solref, solreffriction, solimp, adhesion = (
            native_contact_params(
                geom_condim,
                geom_priority,
                geom_solmix,
                geom_solref,
                geom_solimp,
                geom_friction,
                geom_margin,
                geom_gap,
                geom_adhesion,
                pair_dim,
                pair_solref,
                pair_solreffriction,
                pair_solimp,
                pair_margin,
                pair_gap,
                pair_adhesion,
                pair_friction,
                geoms,
                collision_pairid_in[tid][0],
                worldid,
            )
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
            geom_type[geoms[0]],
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
            geom_type[geoms[1]],
            geoms[1],
            worldid,
        )

        for i in range(wp.static(len(callbacks))):
            collision_type1 = wp.static(pairs[i][0])
            collision_type2 = wp.static(pairs[i][1])
            type1 = geom_type[geoms[0]]
            type2 = geom_type[geoms[1]]
            if collision_type1 == type1 and collision_type2 == type2:
                wp.static(callbacks[i])(
                    naconmax_in,
                    geom1,
                    geom2,
                    worldid,
                    margin,
                    gap,
                    condim,
                    friction,
                    solref,
                    solreffriction,
                    solimp,
                    adhesion,
                    geoms,
                    collision_pairid_in[tid],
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

    return primitive_narrowphase
