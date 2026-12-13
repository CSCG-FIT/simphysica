# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scalar EFC impedance conversion for continuous-time IMPLICITFAST rows.

Reference conventions: MuJoCo-Warp 3.17 (see LICENSE.MuJoCo-Warp).
"""

import warp as wp

from . import rigid_types as types
from .rigid_types import vec5


@wp.func
def _impedance(profile: vec5, gap: float):
    low = wp.clamp(profile[0], types.MINIMP, types.MAXIMP)
    high = wp.clamp(profile[1], types.MINIMP, types.MAXIMP)
    width = profile[2]
    if low == high or width <= types.MINVAL:
        return 0.5 * (low + high)
    x = wp.abs(gap) / width
    if x <= 0.0:
        return low
    if x >= 1.0:
        return high
    power = wp.max(1.0, profile[4])
    if power == 1.0:
        return low + x * (high - low)
    mid = wp.clamp(profile[3], types.MINIMP, types.MAXIMP)
    if x <= mid:
        blend = (1.0 / wp.pow(mid, power - 1.0)) * wp.pow(x, power)
    else:
        blend = 1.0 - (1.0 / wp.pow(1.0 - mid, power - 1.0)) * wp.pow(1.0 - x, power)
    return wp.clamp(low + blend * (high - low), low, high)


@wp.func
def write_row(
    flags: int,
    world: int,
    dt: float,
    row: int,
    residual: float,
    gap: float,
    weight: float,
    ref: wp.vec2,
    profile: vec5,
    margin: float,
    speed: float,
    kind: int,
    owner: int,
    kinds: wp.array2d[int],
    owners: wp.array2d[int],
    positions: wp.array2d[float],
    margins: wp.array2d[float],
    diagonals: wp.array2d[float],
    velocities: wp.array2d[float],
    accelerations: wp.array2d[float],
    losses: wp.array2d[float],
    friction_bound: float = 0.0,
):
    """Write a continuous position row or a damping-only DoF friction row."""
    high = wp.clamp(profile[1], types.MINIMP, types.MAXIMP)
    impedance = _impedance(profile, gap)
    tau = ref[0]
    if not (flags & types.DisableBit.REFSAFE):
        tau = wp.max(tau, 2.0 * dt)
    if kind == types.ConstraintType.FRICTION_DOF:
        stiffness = 0.0
    elif ref[0] <= 0.0:
        stiffness = -ref[0] / wp.max(types.MINVAL, high * high)
    else:
        stiffness = 1.0 / wp.max(
            types.MINVAL, high * high * tau * tau * ref[1] * ref[1]
        )
    if ref[1] <= 0.0:
        damping = -ref[1] / wp.max(types.MINVAL, high)
    else:
        damping = 2.0 / wp.max(types.MINVAL, high * tau)
    diagonal = 1.0 / wp.max(types.MINVAL, weight * (1.0 - impedance) / impedance)
    kinds[world, row] = kind
    owners[world, row] = owner
    positions[world, row] = residual + margin
    margins[world, row] = margin
    diagonals[world, row] = diagonal
    velocities[world, row] = speed
    accelerations[world, row] = -stiffness * impedance * residual - damping * speed
    losses[world, row] = friction_bound
    return diagonal
