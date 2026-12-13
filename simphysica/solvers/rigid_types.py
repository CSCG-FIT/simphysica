# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local Warp vector/matrix types, enums, constants, and structs for rigid solvers."""

from __future__ import annotations

import dataclasses
import enum
from typing import Any

import warp as wp

MINVAL = 1.0e-15
MAXVAL = 1.0e10
MINIMP = 0.0001
MAXIMP = 0.9999
MAX_EPAFACES = 5
MAX_EPAHORIZON = 24
M_BLOCK_DENSE_MAX = 64
M_BLOCK_SCALAR_MAX = 6
Q_LD_BLOCK_COMPACT = -2
Q_LD_BLOCK_SPARSE = -1
TILE_SIZE_JTDAJ_DENSE = 16

vec5 = wp.types.vector(length=5, dtype=wp.float32)
vec6 = wp.types.vector(length=6, dtype=wp.float32)
vec10 = wp.types.vector(length=10, dtype=wp.float32)
vec12 = wp.types.vector(length=12, dtype=wp.float32)
mat43 = wp.types.matrix(shape=(4, 3), dtype=wp.float32)
mat43f = mat43
mat55 = wp.types.matrix(shape=(5, 5), dtype=wp.float32)
mat63 = wp.types.matrix(shape=(6, 3), dtype=wp.float32)


class BiasType(enum.IntEnum):
    NONE = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    USER = 5


class BroadphaseFilter(enum.IntFlag):
    PLANE = 1
    SPHERE = 2
    AABB = 4
    OBB = 8


class BroadphaseType(enum.IntEnum):
    NXN = 0
    SAP_TILE = 1
    SAP_SEGMENTED = 2


class ConeType(enum.IntEnum):
    PYRAMIDAL = 0
    ELLIPTIC = 1


class ConstraintState(enum.IntEnum):
    SATISFIED = 0
    QUADRATIC = 1
    LINEARNEG = 2
    LINEARPOS = 3
    CONE = 4


class ConstraintType(enum.IntEnum):
    EQUALITY = 0
    FRICTION_DOF = 1
    FRICTION_TENDON = 2
    LIMIT_JOINT = 3
    LIMIT_TENDON = 4
    CONTACT_FRICTIONLESS = 5
    CONTACT_PYRAMIDAL = 6
    CONTACT_ELLIPTIC = 7


class ContactType(enum.IntFlag):
    CONSTRAINT = 1
    SENSOR = 2
    PASSIVE = 4


class DisableBit(enum.IntFlag):
    CONSTRAINT = 1
    EQUALITY = 2
    FRICTIONLOSS = 4
    LIMIT = 8
    CONTACT = 16
    SPRING = 32
    DAMPER = 64
    GRAVITY = 128
    CLAMPCTRL = 256
    WARMSTART = 512
    FILTERPARENT = 1024
    ACTUATION = 2048
    REFSAFE = 4096
    SENSOR = 8192
    EULERDAMP = 32768
    NATIVECCD = 131072
    ISLAND = 262144
    MULTICCD = 524288


class DynType(enum.IntEnum):
    NONE = 0
    INTEGRATOR = 1
    FILTER = 2
    FILTEREXACT = 3
    MUSCLE = 4
    DCMOTOR = 5
    USER = 7


class EnableBit(enum.IntFlag):
    ENERGY = 2
    INVDISCRETE = 8
    SLEEP = 16


class EqType(enum.IntEnum):
    CONNECT = 0
    WELD = 1
    JOINT = 2
    TENDON = 3
    FLEX = 4
    FLEXSTRAIN = 6


class GainType(enum.IntEnum):
    FIXED = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    SO3 = 4
    USER = 6


class GeomType(enum.IntEnum):
    PLANE = 0
    HFIELD = 1
    SPHERE = 2
    CAPSULE = 3
    ELLIPSOID = 4
    CYLINDER = 5
    BOX = 6
    MESH = 7
    SDF = 8
    FLEX = 105
    TRIANGLE = 999


class IntegratorType(enum.IntEnum):
    EULER = 0
    RK4 = 1
    IMPLICIT = 2
    IMPLICITFAST = 3
    DISCRETE = 4


class JointType(enum.IntEnum):
    FREE = 0
    BALL = 1
    SLIDE = 2
    HINGE = 3


class ObjType(enum.IntEnum):
    UNKNOWN = 0
    BODY = 1
    XBODY = 2
    GEOM = 5
    SITE = 6
    CAMERA = 7
    FLEX = 9


class OverflowType(enum.IntFlag):
    NEFC = 1
    NJMAX_NNZ = 2
    BROADPHASE = 4
    NARROWPHASE = 8
    CCD = 16
    HFIELD = 32
    CONTACT_MATCH = 64
    NVMAX = 128
    EPA_HORIZON = 256
    ITERATIONS = 512
    LS_ITERATIONS = 1024
    TACTILE = 2048


class SolverType(enum.IntEnum):
    CG = 1
    NEWTON = 2


class TrnType(enum.IntEnum):
    JOINT = 0
    JOINTINPARENT = 1
    SLIDERCRANK = 2
    TENDON = 3
    SITE = 4
    BODY = 5


@dataclasses.dataclass
class SolverContext:
    """Workspace arrays for the rigid constraint solver."""

    Jaref: wp.array2d[float]
    search_dot: wp.array[float]
    done: wp.array[bool]
    grad: wp.array2d[float]
    grad_dot: wp.array[float]
    newton_decrement: wp.array[float]
    Mgrad: wp.array2d[float]
    search: wp.array2d[float]
    mv: wp.array2d[float]
    jv: wp.array2d[float]
    quad: wp.array2d[wp.vec3]
    alpha: wp.array[float]
    grad_scale: wp.array[float]
    state_changed_count: wp.array[int]
    improvement: wp.array[float]
    ls_exhausted: wp.array[bool]
    search_unchanged: wp.array[bool]
    prev_grad: wp.array2d[float]
    prev_Mgrad: wp.array2d[float]
    beta: wp.array[float]
    h: wp.array3d[float]
    hfactor: wp.array3d[float]
    quad_changed_ids: wp.array2d[int]
    quad_changed_count: wp.array[int]
    inertia_scale: wp.array[float]
    compact_m_full: Any = None
    compact_d_full: Any = None
    efm_con: tuple | None = None
    flex_scratch: tuple | None = None
    solve_ld_scratch: wp.array | None = None


@wp.struct
class Geom:
    """Geometry properties bundled for pairwise narrow-phase collision."""

    pos: wp.vec3
    rot: wp.mat33
    normal: wp.vec3
    size: wp.vec3
    margin: float
    polyvert: mat63
    vertadr: int
    vertnum: int
    vert: wp.array[wp.vec3]
    graphadr: int
    graph: wp.array[int]
    mesh_polynum: int
    mesh_polyadr: int
    mesh_polynormal: wp.array[wp.vec3]
    mesh_polyvertadr: wp.array[int]
    mesh_polyvertnum: wp.array[int]
    mesh_polyvert: wp.array[int]
    mesh_polymapadr: wp.array[int]
    mesh_polymapnum: wp.array[int]
    mesh_polymap: wp.array[int]
    index: int


@dataclasses.dataclass
class CollisionContext:
    """Intermediate candidate arrays shared between broadphase and narrowphase."""

    collision_pair: wp.array
    collision_pairid: wp.array
    collision_worldid: wp.array


@wp.struct
class GJKResult:
    separated: bool
    dist: float
    x1: wp.vec3
    x2: wp.vec3
    dim: int
    simplex: mat43
    simplex1: mat43
    simplex2: mat43
    simplex_index1: wp.vec4i
    simplex_index2: wp.vec4i
    index1: int
    index2: int


@wp.struct
class Polytope:
    status: int
    vert: wp.array[wp.vec3]
    vert_index: wp.array[int]
    nvert: int
    center: wp.vec3
    face: wp.array[int]
    face_pr: wp.array[wp.vec3]
    face_norm2: wp.array[float]
    nface: int
    horizon: wp.array[int]
    nhorizon: int


@wp.struct
class SupportPoint:
    point: wp.vec3
    cached_index: int
    vertex_index: int
