"""Author explicit rigid contact laws using Newton shape indices."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from .attributes import register_physics_attributes

_VECTORS = {"friction": 5, "solref": 2, "solreffriction": 2, "solimp": 5}
_FIELDS = {"shape0", "shape1", "condim", "margin", "gap", *_VECTORS}


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def add_contact_pairs(builder, pairs, *, world=0):
    """Append explicit contact laws before ``builder.finalize()``.

    Each mapping must contain ``shape0`` and ``shape1`` (Newton shape indices),
    ``condim`` (1, 3, 4 or 6), ``friction`` (five coefficients), ``solref`` and
    ``solreffriction`` (two values each), ``solimp`` (five values), ``margin``
    and ``gap``. The two tangential and two rolling friction coefficients stay
    independent, and ``solreffriction=(0, 0)`` inherits the normal ``solref``.

    ``world`` is the Newton world index, or -1 for a global pair. The returned
    tuple contains the appended pair indices. A batch is validated completely
    before any rows are added; repeating an unordered pair in the same world
    raises ``ValueError``. Existing pair laws are never replaced.
    """
    world = _integer(world, "world")
    if world < -1:
        raise ValueError("world must be -1 or a nonnegative world index")
    seen = set()
    attributes = builder.custom_attributes
    old0 = attributes.get("rigid:pair_geom1")
    old1 = attributes.get("rigid:pair_geom2")
    old_world = attributes.get("rigid:pair_world")
    if old0 is not None and old1 is not None:
        values0, values1 = old0.values or [], old1.values or []
        worlds = old_world.values or [] if old_world is not None else []
        for i, (a, b) in enumerate(zip(values0, values1)):
            if a is None or b is None or a < 0 or b < 0:
                continue
            w = worlds[i] if i < len(worlds) and worlds[i] is not None else 0
            seen.add((int(w), *sorted((int(a), int(b)))))
    rows = []
    for pair in pairs:
        if not isinstance(pair, Mapping) or set(pair) != _FIELDS:
            raise ValueError(f"A contact pair must contain exactly {sorted(_FIELDS)}")
        a = _integer(pair["shape0"], "shape0")
        b = _integer(pair["shape1"], "shape1")
        if not 0 <= a < builder.shape_count or not 0 <= b < builder.shape_count:
            raise ValueError("Contact pair shape index is out of range")
        if a == b:
            raise ValueError("A contact pair must reference two different shapes")
        key = (world, *sorted((a, b)))
        if key in seen:
            raise ValueError("An explicit contact pair already exists in this world")
        seen.add(key)
        dimension = _integer(pair["condim"], "condim")
        if dimension not in {1, 3, 4, 6}:
            raise ValueError("condim must be 1, 3, 4 or 6")
        row = {
            "rigid:pair_world": world,
            "rigid:pair_geom1": a,
            "rigid:pair_geom2": b,
            "rigid:pair_condim": dimension,
        }
        for name, length in _VECTORS.items():
            try:
                values = np.asarray(pair[name], dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{name} must contain {length} finite values"
                ) from error
            if values.shape != (length,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain {length} finite values")
            if name == "friction" and np.any(values < 0):
                raise ValueError("friction coefficients must be nonnegative")
            row[f"rigid:pair_{name}"] = tuple(float(value) for value in values)
        margin = _scalar(pair["margin"], "margin")
        if margin < 0:
            raise ValueError("margin must be nonnegative")
        row["rigid:pair_margin"] = margin
        row["rigid:pair_gap"] = _scalar(pair["gap"], "gap")
        rows.append(row)
    if not rows:
        return ()
    register_physics_attributes(builder)
    result = builder.add_custom_values_batch(rows)
    return tuple(row["rigid:pair_world"] for row in result)
