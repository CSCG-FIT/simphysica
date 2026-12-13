# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified radial projection and tangent fallback; accompanying license:
# LICENSE.MuJoCo-Warp.

"""Stable native plane/cylinder manifolds for the rigid solver.

Near parallel axes, subtracting axis*dot(axis, normal)-normal magnifies a
float32 unit-vector residual into a false radial displacement. A double
cross computes the same tangent direction without that cancellation. The
original four-point manifold and degeneracy threshold are retained; its
fallback uses an actual tangent for arbitrary world orientations.

The manifold construction follows rigid_solver.collision_primitive_core;
only its radial arithmetic and degenerate tangent are corrected here. The
local plane/solid narrowphase (plane_solids) calls it directly.
"""

from typing import Tuple

import warp as wp

from .contact_math import safe_div
from .rigid_types import MAXVAL, mat43f


@wp.func
def _plane_cylinder(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    cylinder_center: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> Tuple[wp.vec4, mat43f, wp.vec3]:
    """Plane/cylinder manifold with a cancellation-free radial projection.

    Args:
      plane_normal: Normal vector of the plane.
      plane_pos: Position point on the plane.
      cylinder_center: Center position of the cylinder.
      cylinder_axis: Axis direction of the cylinder.
      cylinder_radius: Radius of the cylinder.
      cylinder_half_height: Half height of the cylinder.

    Returns:
      - Vector of contact distances.
      - Matrix of contact positions (one per row).
      - Matrix of contact normal vectors (one per row).
    """
    # Initialize output matrices
    contact_dist = wp.vec4(MAXVAL)
    contact_pos = mat43f()
    contact_count = 0

    n = plane_normal
    axis = cylinder_axis

    # Project, make sure axis points toward plane
    prjaxis = wp.dot(n, axis)
    if prjaxis > 0:
        axis = -axis
        prjaxis = -prjaxis

    # Compute normal distance from plane to cylinder center
    dist0 = wp.dot(cylinder_center - plane_pos, n)

    # Double cross avoids subtracting two almost identical unit vectors.
    # Their float32 norm error otherwise becomes millimetres after normalizing.
    vec = wp.cross(axis, wp.cross(axis, n))
    len_sqr = wp.dot(vec, vec)

    # If vector is nondegenerate, normalize and scale by radius
    # Otherwise choose a genuine tangent, including on rotated planes.
    vec = wp.where(
        len_sqr >= 1e-12,
        vec * safe_div(cylinder_radius, wp.sqrt(len_sqr)),
        wp.normalize(
            wp.cross(
                axis,
                wp.where(
                    wp.abs(axis[0]) < 0.5,
                    wp.vec3(1.0, 0.0, 0.0),
                    wp.vec3(0.0, 1.0, 0.0),
                ),
            )
        )
        * cylinder_radius,
    )

    # Project scaled vector on normal
    prjvec = wp.dot(vec, n)

    # Scale cylinder axis by half-length
    axis = axis * cylinder_half_height
    prjaxis = prjaxis * cylinder_half_height

    # First contact point (end cap closer to plane)
    dist1 = dist0 + prjaxis + prjvec
    pos1 = cylinder_center + vec + axis - n * (dist1 * 0.5)
    contact_dist[contact_count] = dist1
    contact_pos[contact_count] = pos1
    contact_count = contact_count + 1

    # Second contact point (end cap farther from plane)
    dist2 = dist0 - prjaxis + prjvec
    pos2 = cylinder_center + vec - axis - n * (dist2 * 0.5)
    contact_dist[contact_count] = dist2
    contact_pos[contact_count] = pos2
    contact_count = contact_count + 1

    # Try triangle contact points on side closer to plane
    prjvec1 = -prjvec * 0.5
    dist3 = dist0 + prjaxis + prjvec1
    # Compute sideways vector scaled by radius*sqrt(3)/2
    vec1 = wp.cross(vec, axis)
    vec1 = wp.normalize(vec1) * (cylinder_radius * wp.sqrt(3.0) * 0.5)

    # Add contact point A - adjust to closest side
    pos3 = cylinder_center + vec1 + axis - vec * 0.5 - n * (dist3 * 0.5)
    contact_dist[contact_count] = dist3
    contact_pos[contact_count] = pos3
    contact_count = contact_count + 1

    # Add contact point B - adjust to closest side
    pos4 = cylinder_center - vec1 + axis - vec * 0.5 - n * (dist3 * 0.5)
    contact_dist[contact_count] = dist3
    contact_pos[contact_count] = pos4
    contact_count = contact_count + 1

    return contact_dist, contact_pos, n
