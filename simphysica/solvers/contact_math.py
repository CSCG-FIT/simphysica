# SPDX-License-Identifier: Apache-2.0
"""Local contact arithmetic, implemented on Warp without upstream solver calls.

Rigid solver integration conventions.
``support._decode_pyramid`` (Apache-2.0; see LICENSE.MuJoCo-Warp). The formulas
below follow row enumeration and friction-pyramid basis reconstruction. They do
not invoke, inherit from, or patch the reference implementation.

These are unchecked device functions: callers supply valid dimensions and
addresses. They do not change contact forces, frames or material conventions.
"""

import warp as wp

vec5 = wp.types.vector(length=5, dtype=wp.float32)

# rigid mjMINVAL, used by the rigid solver collision and constraint code.
MINVAL = wp.constant(1.0e-15)
# the local MINVAL is double epsilon, even in its float32 kernels.
NEWTON_MINVAL = wp.constant(2.220446049250313e-16)


@wp.func
def safe_div(x: float, y: float, zero: float = MINVAL) -> float:
    """Replace an exact zero denominator by ``zero``; tiny nonzero ones are kept."""
    return x / wp.where(y == 0.0, zero, y)


@wp.func
def contact_frame(normal: wp.vec3) -> wp.mat33:
    """Rows are normal, sliding axis 1 and sliding axis 2 (the local convention)."""
    n = wp.normalize(normal)
    if wp.length(n) == 0.0:
        return wp.mat33()
    axis = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(n[1]) < 0.5:
        axis = wp.vec3(0.0, 1.0, 0.0)
    tangent = wp.normalize(axis - wp.dot(axis, n) * n)
    return wp.matrix_from_rows(n, tangent, wp.cross(n, tangent))


@wp.func
def upper_tri_index(n: int, i: int, j: int) -> int:
    """Row-major strict-upper index; requires 0 <= i < j < n.

    Row r contains n-r-1 pairs. Subtract the triangular missing entries from
    i complete rows, then add the offset within row i. Arithmetic is int32;
    callers must keep intermediate products representable, as in the reference.
    """
    preceding = i * (n - 1) - (i * (i - 1)) // 2
    return preceding + (j - i - 1)


@wp.func
def decode_pyramid(
    capacity: int,
    multipliers: wp.array[float],
    start: int,
    friction: vec5,
    dimension: int,
) -> wp.spatial_vector:
    """Reconstruct [normal, tangent1, tangent2, twist, roll1, roll2].

    Supported contact dimensions are 1, 3, 4 and 6. For a frictional contact,
    each direction has two edges: their sum contributes to the normal force,
    their difference times its friction coefficient to that direction. Missing
    trailing edges at capacity are zero, including an incomplete final pair.

    Requires 0 <= start < capacity <= len(multipliers). Dimension 1 reads its
    single normal multiplier directly, matching the current caller contract.
    Forces and torques remain in the contact frame; no adhesion is added here.
    """
    wrench = wp.spatial_vector()
    if dimension == 1:
        wrench[0] = multipliers[start]
    else:
        for direction in range(dimension - 1):
            positive = float(0.0)
            negative = float(0.0)
            edge = start + 2 * direction
            if edge < capacity:
                positive = multipliers[edge]
            if edge + 1 < capacity:
                negative = multipliers[edge + 1]
            wrench[0] += positive + negative
            wrench[direction + 1] = friction[direction] * (positive - negative)
    return wrench
