"""Register rigid-physics custom attributes on a Newton ModelBuilder (pure IO)."""

from __future__ import annotations

import newton
import warp as wp

_VEC5 = wp.types.vector(length=5, dtype=wp.float32)
_DEFAULT_SOLIMP = _VEC5(0.9, 0.95, 0.001, 0.5, 2.0)
_DEFAULT_PAIR_FRICTION = _VEC5(1.0, 1.0, 0.005, 0.0001, 0.0001)
_DEFAULT_SOLREF = wp.vec2(0.02, 1.0)
_SOLREF_MODE_DEFAULT = 2


def register_physics_attributes(builder: newton.ModelBuilder) -> None:
    """Declare rigid contact, joint-limit, gravity-comp, pair, and equality attributes.

    Idempotent: re-registering on the same builder is a no-op.
    """
    ca = type(builder).CustomAttribute
    cf = type(builder).CustomFrequency
    freq = newton.Model.AttributeFrequency
    assign = newton.Model.AttributeAssignment.MODEL
    ns = "rigid"

    if f"{ns}:pair" not in builder.custom_frequencies:
        builder.add_custom_frequency(cf(name="pair", namespace=ns))
    if f"{ns}:equality_constraint" not in builder.custom_frequencies:
        builder.add_custom_frequency(cf(name="equality_constraint", namespace=ns))

    # Shape contact attributes
    for spec in (
        ca(
            name="condim",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.int32,
            default=3,
            namespace=ns,
        ),
        ca(
            name="geom_group",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.int32,
            default=0,
            namespace=ns,
        ),
        ca(
            name="geom_priority",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.int32,
            default=0,
            namespace=ns,
        ),
        ca(
            name="geom_solimp",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_SOLIMP,
            namespace=ns,
        ),
        ca(
            name="geom_solmix",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.float32,
            default=1.0,
            namespace=ns,
        ),
        ca(
            name="solref",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.vec2,
            default=wp.vec2(0.0, 0.0),
            namespace=ns,
        ),
        ca(
            name="solref_mode",
            frequency=freq.SHAPE,
            assignment=assign,
            dtype=wp.int32,
            default=_SOLREF_MODE_DEFAULT,
            namespace=ns,
        ),
        # Body attributes
        ca(
            name="gravcomp",
            frequency=freq.BODY,
            assignment=assign,
            dtype=wp.float32,
            default=0.0,
            namespace=ns,
        ),
        # Joint-DOF limit & friction attributes
        ca(
            name="jnt_actgravcomp",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=wp.bool,
            default=False,
            namespace=ns,
        ),
        ca(
            name="solreflimit",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=wp.vec2,
            default=wp.vec2(0.0, 0.0),
            namespace=ns,
        ),
        ca(
            name="solreflimit_mode",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=wp.int32,
            default=0,
            namespace=ns,
        ),
        ca(
            name="solimplimit",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_SOLIMP,
            namespace=ns,
        ),
        ca(
            name="solreffriction",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=wp.vec2,
            default=_DEFAULT_SOLREF,
            namespace=ns,
        ),
        ca(
            name="solimpfriction",
            frequency=freq.JOINT_DOF,
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_SOLIMP,
            namespace=ns,
        ),
        # Explicit contact-pair attributes
        ca(
            name="pair_world",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.int32,
            default=0,
            references="world",
            namespace=ns,
        ),
        ca(
            name="pair_geom1",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="shape",
            namespace=ns,
        ),
        ca(
            name="pair_geom2",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="shape",
            namespace=ns,
        ),
        ca(
            name="pair_condim",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.int32,
            default=3,
            namespace=ns,
        ),
        ca(
            name="pair_friction",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_PAIR_FRICTION,
            namespace=ns,
        ),
        ca(
            name="pair_solref",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.vec2,
            default=_DEFAULT_SOLREF,
            namespace=ns,
        ),
        ca(
            name="pair_solreffriction",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.vec2,
            default=_DEFAULT_SOLREF,
            namespace=ns,
        ),
        ca(
            name="pair_solimp",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_SOLIMP,
            namespace=ns,
        ),
        ca(
            name="pair_margin",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.float32,
            default=0.0,
            namespace=ns,
        ),
        ca(
            name="pair_gap",
            frequency=f"{ns}:pair",
            assignment=assign,
            dtype=wp.float32,
            default=0.0,
            namespace=ns,
        ),
        # Equality constraint attributes
        ca(
            name="equality_constraint_type",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=0,
            namespace=ns,
        ),
        ca(
            name="equality_constraint_objtype",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=0,
            namespace=ns,
        ),
        ca(
            name="equality_constraint_body1",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="body",
            namespace=ns,
        ),
        ca(
            name="equality_constraint_body2",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="body",
            namespace=ns,
        ),
        ca(
            name="equality_constraint_anchor",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.vec3,
            default=wp.vec3(0.0, 0.0, 0.0),
            namespace=ns,
        ),
        ca(
            name="equality_constraint_torquescale",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.float32,
            default=1.0,
            namespace=ns,
        ),
        ca(
            name="equality_constraint_relpose",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.transform,
            default=wp.transform_identity(),
            namespace=ns,
        ),
        ca(
            name="equality_constraint_joint1",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="joint",
            namespace=ns,
        ),
        ca(
            name="equality_constraint_joint2",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=-1,
            references="joint",
            namespace=ns,
        ),
        ca(
            name="equality_constraint_polycoef",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=_VEC5,
            default=_VEC5(0.0, 0.0, 0.0, 0.0, 0.0),
            namespace=ns,
        ),
        ca(
            name="equality_constraint_label",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=str,
            default="",
            namespace=ns,
        ),
        ca(
            name="equality_constraint_enabled",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.bool,
            default=True,
            namespace=ns,
        ),
        ca(
            name="equality_constraint_world",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.int32,
            default=0,
            references="world",
            namespace=ns,
        ),
        ca(
            name="eq_solref",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=wp.vec2,
            default=_DEFAULT_SOLREF,
            namespace=ns,
        ),
        ca(
            name="eq_solimp",
            frequency=f"{ns}:equality_constraint",
            assignment=assign,
            dtype=_VEC5,
            default=_DEFAULT_SOLIMP,
            namespace=ns,
        ),
    ):
        builder.add_custom_attribute(spec)
