"""Reduced wet-bristle bundle dynamics and optical ink deposition on Warp.

Original implementation informed by Chu/Tai's brush friction/plasticity model
(PG 2002), not a port of their surface energy minimizer. See docs/brush.md.
"""

import warp as wp


@wp.kernel
def update_bristles(
    rest: wp.array(dtype=wp.vec2),
    position: wp.array(dtype=wp.vec2),
    previous: wp.array(dtype=wp.vec2),
    bend: wp.array(dtype=wp.vec2),
    plastic: wp.array(dtype=wp.vec2),
    wetness: wp.array(dtype=float),
    amount: wp.array(dtype=float),
    tip: wp.vec3,
    axis: wp.vec3,
    velocity: wp.vec2,
    depth: float,
    dt: float,
    relaxation: float,
    drag: float,
    plasticity: float,
    depletion: float,
    ink_rate: float,
    contact: int,
    was_contact: int,
):
    i = wp.tid()
    old = position[i]
    width = 0.002 + 0.010 * wp.pow(wp.max(depth, 0.0) / 0.005, 0.6)
    radius = width * 0.5
    tilt = wp.vec2(axis[0], axis[1])
    tilt_length = wp.length(tilt)
    direction = wp.vec2(1.0, 0.0)
    if tilt_length > 1.0e-6:
        direction = tilt / tilt_length
    # Pressure-flattened bristle spread, elongated in the shaft tilt direction.
    offset = rest[i] * radius
    offset += direction * wp.dot(offset, direction) * tilt_length * 1.5
    desired_bend = -velocity * drag + plastic[i]
    max_bend = radius * 0.8
    if wp.length(desired_bend) > max_bend:
        desired_bend = wp.normalize(desired_bend) * max_bend
    alpha = 1.0 - wp.exp(-dt / relaxation)
    if contact == 0:
        desired_bend = wp.vec2(0.0, 0.0)
    bend[i] = bend[i] + alpha * (desired_bend - bend[i])
    # Wet bristles retain a small, slow plastic component across reversals.
    plastic[i] = plastic[i] + (1.0 - wp.exp(-dt / 0.3)) * (
        plasticity * bend[i] - plastic[i]
    )
    current = wp.vec2(tip[0], tip[1]) + offset + bend[i] - tilt * depth * 0.35
    previous[i] = current
    if contact != 0 and was_contact != 0:
        previous[i] = old
    position[i] = current
    amount[i] = 0.0
    if contact != 0:
        speed = wp.length(velocity)
        transfer = dt * ink_rate * (0.2 + 0.8 * wp.min(depth / 0.005, 1.0))
        transfer *= wetness[i] / (1.0 + 8.0 * speed)
        amount[i] = wp.min(transfer, wetness[i])
        wetness[i] = wp.max(0.0, wetness[i] - transfer * depletion)


@wp.kernel
def deposit_ink(
    opacity: wp.array2d(dtype=float),
    previous: wp.array(dtype=wp.vec2),
    position: wp.array(dtype=wp.vec2),
    amount: wp.array(dtype=float),
    origin: wp.vec2,
    pixels_per_m: float,
    footprint: float,
):
    i, j = wp.tid()
    p = origin + wp.vec2(float(i) / pixels_per_m, float(j) / pixels_per_m)
    optical = float(0.0)
    for b in range(position.shape[0]):
        line = position[b] - previous[b]
        t = wp.clamp(
            wp.dot(p - previous[b], line) / wp.max(wp.dot(line, line), 1.0e-12),
            0.0,
            1.0,
        )
        distance = wp.length(p - (previous[b] + t * line))
        radial = wp.max(0.0, 1.0 - distance / footprint)
        optical += amount[b] * radial * radial
    # Beer-Lambert accumulation stays bounded and retains partial dry marks.
    opacity[i, j] = 1.0 - (1.0 - opacity[i, j]) * wp.exp(-optical)
