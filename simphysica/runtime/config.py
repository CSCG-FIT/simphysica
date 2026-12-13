"""Configuration for the reusable rigid-body runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class PhysicsConfig:
    """Newton solver and collision settings.

    ``dt`` is the duration of one physics substep. ``substeps`` is the fixed
    number of substeps captured by a CUDA graph when graph capture is enabled.
    """

    solver: Literal["rigid", "xpbd", "rigid_xpbd", "rigid_sph", "rigid_xpbd_sph"] = (
        "rigid"
    )
    dt: float = 0.004
    substeps: int = 1
    iterations: int = 15
    contact_forces: bool = False
    joint_reactions: bool = field(default=False, kw_only=True)
    xpbd_joint_linear_relaxation: float = field(default=0.7, kw_only=True)
    xpbd_joint_angular_relaxation: float = field(default=0.4, kw_only=True)
    xpbd_rigid_contact_relaxation: float = field(default=0.8, kw_only=True)
    xpbd_rigid_contact_con_weighting: bool = field(default=True, kw_only=True)
    xpbd_angular_damping: float = field(default=0.0, kw_only=True)
    rigid_native_contacts: bool = field(default=False, kw_only=True)
    enable_multiccd: bool = field(default=False, kw_only=True)
    broad_phase: str = "sap"
    include_static_kinematic_pairs: bool = False
    reduce_contacts: bool = True
    deterministic_contacts: bool = False
    rigid_contact_max: int | None = None
    max_triangle_pairs: int = 1_000_000
    narrow_phase_block_dim: int | None = None
    narrow_phase_cooperative: bool = field(default=False, kw_only=True)
    narrow_phase_num_threads: int | None = field(default=None, kw_only=True)
    use_cuda_graph: bool = False
    cuda_graph_capture_on_init: bool = True
    cuda_graph_host_callbacks: bool = False
    """Replay a one-substep graph between live host hooks, preserving every sample."""

    # the rigid solver settings used by the existing manipulation demos.
    constraint_solver: str = "newton"
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    njmax: int = 500
    nconmax: int = 500
    ls_iterations: int = 100
    impratio: float = 1000.0
    noslip_iterations: int = field(default=0, kw_only=True)
    noslip_tolerance: float = field(default=1e-6, kw_only=True)
    block_solve: bool = field(default=False, kw_only=True)
    """Partition the current Hessian on GPU; large components use the full solve."""

    # SPH microsteps and material properties (SI), coupled to Newton rigid bodies.
    # ``sph_method`` selects the pressure model: "wcsph" (equation of state,
    # needs ~0.05 ms steps), "dfsph" (fixed density/divergence projection),
    # or "iisph" (implicit pressure solve, stable at
    # ~0.5-1 ms steps at the same sample spacing).
    sph_method: Literal["wcsph", "iisph", "dfsph"] = field(
        default="wcsph", kw_only=True
    )
    sph_density_iterations: int = field(default=4, kw_only=True)
    sph_divergence_iterations: int = field(default=2, kw_only=True)
    sph_neighbor_cache: bool = field(default=False, kw_only=True)
    sph_prune_contacts: bool = field(default=False, kw_only=True)
    sph_dt: float = field(default=0.00005, kw_only=True)
    sph_density: float = field(default=998.0, kw_only=True)
    sph_viscosity: float = field(default=0.001, kw_only=True)
    sph_stiffness: float = field(default=50000.0, kw_only=True)
    # IISPH pressure solve: Jacobi iteration bounds, the largest positive
    # density error (relative to rest density) that ends the iteration, and
    # the relaxation factor.
    sph_max_iterations: int = field(default=100, kw_only=True)
    sph_min_iterations: int = field(default=2, kw_only=True)
    sph_density_tolerance: float = field(default=0.001, kw_only=True)
    sph_relaxation: float = field(default=0.5, kw_only=True)
    # A fixed IISPH iteration count has no host readback, which lets the
    # fluid substep be captured in the CUDA graph (``use_cuda_graph``).
    sph_fixed_iterations: int | None = field(default=None, kw_only=True)
    # rigid_xpbd_sph: the contiguous equal-mass water range; other particles
    # remain XPBD deformables.
    sph_particle_start: int | None = field(default=None, kw_only=True)
    sph_particle_count: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.sph_density_iterations < 1 or self.sph_divergence_iterations < 1:
            raise ValueError("DFSPH iteration counts must be positive")
        if self.solver in {"rigid_sph", "rigid_xpbd_sph"} and self.use_cuda_graph:
            if not self.cuda_graph_host_callbacks:
                raise ValueError(
                    f"{self.solver} can only be captured with cuda_graph_host_callbacks:"
                    " the SPH spatial hash is rebuilt on the host before each replay"
                )
            if self.sph_method == "iisph" and self.sph_fixed_iterations is None:
                raise ValueError(
                    "capturing an IISPH substep requires sph_fixed_iterations "
                    "(the tolerance loop reads the density error on the host)"
                )
        if self.solver == "rigid_xpbd_sph" and (
            self.sph_particle_start is None or self.sph_particle_count is None
        ):
            raise ValueError("rigid_xpbd_sph requires the WCSPH particle range")
        if self.cuda_graph_host_callbacks and (
            not self.use_cuda_graph or self.substeps != 1
        ):
            raise ValueError("Host callbacks require a one-substep CUDA graph")
        for name in ("xpbd_joint_linear_relaxation", "xpbd_joint_angular_relaxation"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1]")
        if not 0.0 < self.xpbd_rigid_contact_relaxation <= 1.0:
            raise ValueError("xpbd_rigid_contact_relaxation must be in (0, 1]")
        if (
            not math.isfinite(self.xpbd_angular_damping)
            or self.xpbd_angular_damping < 0.0
        ):
            raise ValueError("xpbd_angular_damping must be finite and nonnegative")
        if (self.rigid_native_contacts or self.enable_multiccd) and self.solver not in {
            "rigid",
            "rigid_xpbd",
            "rigid_sph",
            "rigid_xpbd_sph",
        }:
            raise ValueError("Rigid contact options require a rigid solver")
        for name in ("sph_dt", "sph_density", "sph_stiffness"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.sph_viscosity) or self.sph_viscosity < 0:
            raise ValueError("sph_viscosity must be finite and nonnegative")
        if self.sph_method not in {"wcsph", "iisph", "dfsph"}:
            raise ValueError("sph_method must be 'wcsph', 'iisph' or 'dfsph'")
        if self.sph_max_iterations < 1 or self.sph_min_iterations < 1:
            raise ValueError("sph iteration counts must be positive")
        if self.sph_min_iterations > self.sph_max_iterations:
            raise ValueError("sph_min_iterations must not exceed sph_max_iterations")
        if not 0.0 < self.sph_density_tolerance < 1.0:
            raise ValueError("sph_density_tolerance must be in (0, 1)")
        if not 0.0 < self.sph_relaxation <= 1.0:
            raise ValueError("sph_relaxation must be in (0, 1]")
        if self.sph_fixed_iterations is not None and self.sph_fixed_iterations < 1:
            raise ValueError("sph_fixed_iterations must be positive")
        if self.dt <= 0.0:
            raise ValueError("physics dt must be positive")
        if self.substeps <= 0:
            raise ValueError("physics substeps must be positive")
        if self.iterations <= 0:
            raise ValueError("solver iterations must be positive")
        if (
            not isinstance(self.noslip_iterations, int)
            or isinstance(self.noslip_iterations, bool)
            or self.noslip_iterations < 0
        ):
            raise ValueError("noslip_iterations must be a nonnegative integer")
        if not math.isfinite(self.noslip_tolerance) or self.noslip_tolerance < 0:
            raise ValueError("noslip_tolerance must be finite and nonnegative")
        if self.noslip_iterations and self.solver not in {
            "rigid",
            "rigid_xpbd",
            "rigid_sph",
            "rigid_xpbd_sph",
        }:
            raise ValueError("no-slip requires a rigid solver")
        if self.noslip_iterations and self.integrator == "discrete":
            raise ValueError("no-slip is not supported by the discrete integrator")
        if self.max_triangle_pairs <= 0:
            raise ValueError("max_triangle_pairs must be positive")
        if (
            self.narrow_phase_num_threads is not None
            and self.narrow_phase_num_threads < 1
        ):
            raise ValueError("narrow_phase_num_threads must be positive")
        if self.narrow_phase_block_dim is not None and not (
            1 <= self.narrow_phase_block_dim <= 1024
        ):
            raise ValueError("narrow_phase_block_dim must be in [1, 1024]")


@dataclass(frozen=True)
class RigidSimulationConfig:
    """Public runtime configuration.

    Environment origins are translations in meters. Newton models without
    explicit worlds are treated as a single environment.
    """

    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    num_envs: int | None = None
    env_origins: tuple[tuple[float, float, float], ...] | None = None
    check_finite: bool = True
    failure_mode: Literal["raise", "isolate"] = "raise"
    max_abs_position: float = 1.0e4
    max_linear_speed: float = 1.0e3
    max_angular_speed: float = 1.0e3
    max_joint_limit_violation: float = 0.1
    enforce_joint_limits: bool = True
    joint_limit_tolerance: float = 1.0e-5
    # Zero disables host-side runtime diagnostics.  A positive value checks
    # every N simulation frames; the default preserves the existing
    # fail-fast behavior.  This is especially useful for CUDA Graph rollout,
    # where a per-frame device-to-host health readback otherwise serializes
    # every graph replay.
    diagnostics_interval: int = 1
    gravity_disabled_body_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.num_envs is not None and self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if self.joint_limit_tolerance < 0.0:
            raise ValueError("joint_limit_tolerance must be non-negative")
        if self.diagnostics_interval < 0:
            raise ValueError("diagnostics_interval must be non-negative")
        if len(set(self.gravity_disabled_body_ids)) != len(
            self.gravity_disabled_body_ids
        ) or any(body_id < 0 for body_id in self.gravity_disabled_body_ids):
            raise ValueError(
                "gravity_disabled_body_ids must contain unique non-negative indices"
            )
        for name in (
            "max_abs_position",
            "max_linear_speed",
            "max_angular_speed",
            "max_joint_limit_violation",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.env_origins is not None:
            if self.num_envs is not None and len(self.env_origins) != self.num_envs:
                raise ValueError("env_origins length must match num_envs")
            if any(len(origin) != 3 for origin in self.env_origins):
                raise ValueError("each environment origin must contain three values")
