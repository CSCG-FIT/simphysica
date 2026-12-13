# SPDX-License-Identifier: Apache-2.0
"""Contact material rules for the Newton packer and native the rigid solver path.

The two paths share value-level mixing rules, but have different tiny-solmix
thresholds and model array layouts. Explicit native pairs carry fully specified
parameters, including a separate tangential reference and an adhesion force.
"""

import warp as wp

from .contact_math import MINVAL, NEWTON_MINVAL, vec5

_MIN_FRICTION = wp.constant(1.0e-5)


@wp.func
def _mix(pa: int, pb: int, wa: float, wb: float, minimum: float):
    if pa != pb:
        return wp.where(pa > pb, 1.0, 0.0)
    if wa < minimum and wb < minimum:
        return 0.5
    if wa < minimum and wb >= minimum:
        return 0.0
    if wb < minimum and wa >= minimum:
        return 1.0
    return wa / wp.where(wa + wb == 0.0, minimum, wa + wb)


@wp.func
def _implicit(
    pa: int,
    pb: int,
    mix: float,
    da: int,
    db: int,
    fa: wp.vec3,
    fb: wp.vec3,
    ra: wp.vec2,
    rb: wp.vec2,
    ia: vec5,
    ib: vec5,
):
    dim = wp.max(da, db)
    f = wp.max(fa, fb)
    if pa > pb:
        dim = da
        f = fa
    elif pb > pa:
        dim = db
        f = fb
    slide = wp.max(_MIN_FRICTION, f[0])
    twist = wp.max(_MIN_FRICTION, f[1])
    roll = wp.max(_MIN_FRICTION, f[2])
    friction = vec5(slide, slide, twist, roll, roll)
    if ra[0] > 0.0 and rb[0] > 0.0:
        ref = mix * ra + (1.0 - mix) * rb
    else:
        ref = wp.min(ra, rb)
    return dim, friction, ref, mix * ia + (1.0 - mix) * ib


@wp.func
def contact_params(
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geoms: wp.vec2i,
    worldid: int,
):
    """Implicit materials with pre-expanded Newton packer arrays."""
    a, b = geoms[0], geoms[1]
    pa, pb = geom_priority[a], geom_priority[b]
    mix = _mix(pa, pb, geom_solmix[worldid, a], geom_solmix[worldid, b], NEWTON_MINVAL)
    dim, friction, ref, imp = _implicit(
        pa,
        pb,
        mix,
        geom_condim[a],
        geom_condim[b],
        geom_friction[worldid, a],
        geom_friction[worldid, b],
        geom_solref[worldid, a],
        geom_solref[worldid, b],
        geom_solimp[worldid, a],
        geom_solimp[worldid, b],
    )
    margin = geom_margin[worldid, a] + geom_margin[worldid, b]
    gap = geom_gap[worldid, a] + geom_gap[worldid, b]
    return margin, gap, dim, friction, ref, wp.vec2(), imp, mix


@wp.func
def native_margin_gap(
    margin: wp.array2d[float],
    gap: wp.array2d[float],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    geoms: wp.vec2i,
    pair: int,
    w: int,
):
    if pair >= 0:
        return pair_margin[w % pair_margin.shape[0], pair], pair_gap[
            w % pair_gap.shape[0], pair
        ]
    a, b = geoms[0], geoms[1]
    mw, gw = w % margin.shape[0], w % gap.shape[0]
    return margin[mw, a] + margin[mw, b], gap[gw, a] + gap[gw, b]


@wp.func
def native_material(
    geom_dim: wp.array[int],
    priority: wp.array[int],
    solmix: wp.array2d[float],
    solref: wp.array2d[wp.vec2],
    solimp: wp.array2d[vec5],
    friction: wp.array2d[wp.vec3],
    adhesion: wp.array2d[float],
    pair_dim: wp.array[int],
    pair_ref: wp.array2d[wp.vec2],
    pair_tanref: wp.array2d[wp.vec2],
    pair_imp: wp.array2d[vec5],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    geoms: wp.vec2i,
    pair: int,
    w: int,
):
    """Resolve a broadphase candidate's native, independently batched fields."""
    if pair >= 0:
        f = pair_friction[w % pair_friction.shape[0], pair]
        clipped = vec5()
        for i in range(5):
            clipped[i] = wp.max(_MIN_FRICTION, f[i])
        return (
            pair_dim[pair],
            clipped,
            pair_ref[w % pair_ref.shape[0], pair],
            pair_tanref[w % pair_tanref.shape[0], pair],
            pair_imp[w % pair_imp.shape[0], pair],
            pair_adhesion[w % pair_adhesion.shape[0], pair],
        )
    a, b = geoms[0], geoms[1]
    pa, pb = priority[a], priority[b]
    mw = w % solmix.shape[0]
    mix = _mix(pa, pb, solmix[mw, a], solmix[mw, b], MINVAL)
    fw, rw, iw = w % friction.shape[0], w % solref.shape[0], w % solimp.shape[0]
    dim, f5, ref, imp = _implicit(
        pa,
        pb,
        mix,
        geom_dim[a],
        geom_dim[b],
        friction[fw, a],
        friction[fw, b],
        solref[rw, a],
        solref[rw, b],
        solimp[iw, a],
        solimp[iw, b],
    )
    aw = w % adhesion.shape[0]
    adhesive = adhesion[aw, a] + adhesion[aw, b]
    if pa > pb:
        adhesive = adhesion[aw, a]
    elif pb > pa:
        adhesive = adhesion[aw, b]
    return (
        dim,
        f5,
        ref,
        wp.vec2(),
        imp,
        adhesive,
    )


@wp.func
def native_contact_params(
    geom_dim: wp.array[int],
    priority: wp.array[int],
    solmix: wp.array2d[float],
    solref: wp.array2d[wp.vec2],
    solimp: wp.array2d[vec5],
    friction: wp.array2d[wp.vec3],
    margin: wp.array2d[float],
    gap: wp.array2d[float],
    adhesion: wp.array2d[float],
    pair_dim: wp.array[int],
    pair_ref: wp.array2d[wp.vec2],
    pair_tanref: wp.array2d[wp.vec2],
    pair_imp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    geoms: wp.vec2i,
    pair: int,
    w: int,
):
    """Resolve geometry bands and materials together for the primitive pipeline."""
    band, padding = native_margin_gap(
        margin, gap, pair_margin, pair_gap, geoms, pair, w
    )
    dim, coef, ref, tanref, imp, adhesive = native_material(
        geom_dim,
        priority,
        solmix,
        solref,
        solimp,
        friction,
        adhesion,
        pair_dim,
        pair_ref,
        pair_tanref,
        pair_imp,
        pair_adhesion,
        pair_friction,
        geoms,
        pair,
        w,
    )
    return band, padding, dim, coef, ref, tanref, imp, adhesive
