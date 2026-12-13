"""Low-level Newton world used by the public rigid runtime."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from types import MethodType

import newton
import numpy as np
import warp as wp

from .config import PhysicsConfig


def _collision_pipeline(model, config: PhysicsConfig, kwargs, refresh=False):
    from ..solvers.collision_pipeline import CollisionPipeline

    return CollisionPipeline(
        model,
        block_dim=config.narrow_phase_block_dim,
        num_threads=config.narrow_phase_num_threads,
        cooperative=config.narrow_phase_cooperative,
        **kwargs,
    )


_SOLVERS = ("rigid", "xpbd", "rigid_xpbd", "rigid_sph", "rigid_xpbd_sph")


def _check_solver(model: newton.Model, config: PhysicsConfig) -> None:
    """Reject solvers whose step would run Newton's own numerics."""
    if config.solver == "vbd":
        raise ValueError(
            "solver='vbd' is not supported: Newton's VBD step has no local "
            "implementation"
        )
    if config.solver not in _SOLVERS:
        raise ValueError(
            f"unknown solver {config.solver!r}; expected one of {_SOLVERS}"
        )
    if config.solver == "xpbd" and model.particle_count:
        raise ValueError(
            "solver='xpbd' with particles is not supported: Newton's XPBD "
            "particle/FEM step has no local implementation; use "
            "solver='rigid_xpbd' for springs, bending edges and tetrahedra"
        )


@wp.kernel
def _cancel_body_gravity(
    body_ids: wp.array(dtype=wp.int32),
    body_mass: wp.array(dtype=wp.float32),
    body_world: wp.array(dtype=wp.int32),
    gravity: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    body_id = body_ids[wp.tid()]
    world_id = wp.max(body_world[body_id], 0)
    force = -body_mass[body_id] * gravity[world_id]
    body_f[body_id] = body_f[body_id] + wp.spatial_vector(force, wp.vec3())


@wp.kernel
def _apply_explicit_pair_margins(
    contact_count: wp.array(dtype=wp.int32),
    contact_geoms: wp.array(dtype=wp.vec2i),
    contact_world: wp.array(dtype=wp.int32),
    contact_capacity: int,
    geom_count: int,
    pair_keys: wp.array(dtype=wp.int64),
    pair_margins: wp.array(dtype=wp.float32),
    contact_includemargin: wp.array(dtype=wp.float32),
) -> None:
    tid = wp.tid()
    count = wp.min(contact_count[0], contact_capacity)
    if tid >= count:
        return
    geoms = contact_geoms[tid]
    lo = wp.min(geoms[0], geoms[1])
    hi = wp.max(geoms[0], geoms[1])
    world = contact_world[tid]
    key = (
        wp.int64(world) * wp.int64(geom_count) * wp.int64(geom_count)
        + wp.int64(lo) * wp.int64(geom_count)
        + wp.int64(hi)
    )
    left = int(0)  # noqa: UP018, RUF046 -- Warp needs a mutable loop variable.
    right = int(pair_keys.shape[0])
    while left < right:
        middle = (left + right) // 2
        if pair_keys[middle] < key:
            left = middle + 1
        else:
            right = middle
    if left < pair_keys.shape[0] and pair_keys[left] == key:
        contact_includemargin[tid] = pair_margins[left]


class _PairMarginOverrides:
    """Patch explicit pair margins onto Newton's default rigid packing path."""

    def __init__(self, model: newton.Model, solver) -> None:
        attributes = getattr(model, "rigid", None)
        pair_world = getattr(attributes, "pair_world", None)
        pair_geom1 = getattr(attributes, "pair_geom1", None)
        pair_geom2 = getattr(attributes, "pair_geom2", None)
        pair_margin = getattr(attributes, "pair_margin", None)
        if (
            pair_world is None
            or pair_geom1 is None
            or pair_geom2 is None
            or pair_margin is None
        ):
            self.keys = None
            self.margins = None
            return

        if solver.shape_to_rigid_geom is None:
            solver._create_inverse_shape_mapping()
        shape_to_geom = np.asarray(solver.shape_to_rigid_geom.numpy(), dtype=np.int64)
        worlds = np.asarray(pair_world.numpy(), dtype=np.int64)
        shape0 = np.asarray(pair_geom1.numpy(), dtype=np.int64)
        shape1 = np.asarray(pair_geom2.numpy(), dtype=np.int64)
        geom0 = shape_to_geom[shape0]
        geom1 = shape_to_geom[shape1]
        valid = (geom0 >= 0) & (geom1 >= 0)
        authored_margins = np.asarray(pair_margin.numpy(), dtype=np.float32)
        # Newton materializes default-zero arrays for all attributes sharing
        # the explicit-pair frequency, even when only pair_friction was
        # authored. All-zero margins therefore mean "no override" here.
        if not np.any(authored_margins != 0.0):
            self.keys = None
            self.margins = None
            return
        geom_count = int(solver.rigid_model.ngeom)
        keys = (
            worlds[valid] * geom_count * geom_count
            + np.minimum(geom0[valid], geom1[valid]) * geom_count
            + np.maximum(geom0[valid], geom1[valid])
        )
        margins = authored_margins[valid]
        order = np.argsort(keys)
        if np.any(np.diff(keys[order]) == 0):
            raise ValueError("duplicate explicit rigid pair-margin geom pair")
        self.geom_count = geom_count
        self.keys = wp.array(keys[order], dtype=wp.int64, device=model.device)
        self.margins = wp.array(margins[order], dtype=wp.float32, device=model.device)

    def install(self, solver) -> None:
        if self.keys is None:
            return
        original_convert = solver._pack_external_contacts

        def convert_with_pair_margins(
            solver_instance, model, state_in, contacts
        ) -> None:
            original_convert(model, state_in, contacts)
            capacity = int(solver_instance.rigid_data.naconmax)
            wp.launch(
                _apply_explicit_pair_margins,
                dim=capacity,
                inputs=(
                    solver_instance.rigid_data.nacon,
                    solver_instance.rigid_data.contact.geom,
                    solver_instance.rigid_data.contact.worldid,
                    capacity,
                    self.geom_count,
                    self.keys,
                    self.margins,
                    solver_instance.rigid_data.contact.includemargin,
                ),
                device=model.device,
            )

        solver._pack_external_contacts = MethodType(convert_with_pair_margins, solver)
        solver._pair_margin_overrides = self


def _instantiate_cuda_graph(graph) -> None:
    """Create ``graph``'s executable now rather than at its first launch.

    ``wp.capture_end`` leaves ``graph_exec`` empty and ``wp.capture_launch``
    instantiates on first use. Whatever runs on the device in between becomes
    part of the conditions instantiation sees: in a tea-steeping scene (XPBD tea
    bag plus IISPH water) the first policy-camera render (Vulkan interop) made
    ``cudaGraphInstantiateWithFlags`` return ``cudaErrorInvalidValue`` on every
    seed, while the same graph instantiated before the render, or never
    rendered, replays normally. Instantiating straight after capture makes the
    graph independent of later device work. This is the call
    ``wp.capture_launch`` makes; Warp has no public instantiate-only API.
    """

    import warp._src.context as warp_context

    runtime = warp_context.runtime
    executable = ctypes.c_void_p()
    if not runtime.core.wp_cuda_graph_create_exec(
        graph.device.context,
        graph.device.stream.cuda_stream,
        graph.graph,
        ctypes.byref(executable),
    ):
        raise RuntimeError(
            f"CUDA graph instantiation failed: {runtime.get_error_string()}"
        )
    graph.graph_exec = executable


class SimulationWorld:
    """Own Newton state, control, collision, contacts, and one solver."""

    def __init__(
        self,
        model: newton.Model,
        config: PhysicsConfig,
        *,
        gravity_disabled_body_ids: tuple[int, ...] = (),
    ) -> None:
        _check_solver(model, config)
        self.model = model
        self.config = config
        if config.contact_forces:
            model.request_contact_attributes("force")
        if config.joint_reactions:
            model.request_state_attributes("body_parent_f")
        self.state_0 = model.state()
        self.state_1 = model.state()
        from ..solvers.kinematics import prepare_articulation_fk

        fk = prepare_articulation_fk(model)
        if fk is None:
            newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        else:
            fk.eval(model.joint_q, model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

        pipeline_kwargs: dict[str, object] = {
            "reduce_contacts": config.reduce_contacts,
            "deterministic": config.deterministic_contacts,
            "broad_phase": config.broad_phase,
            "include_static_kinematic_pairs": config.include_static_kinematic_pairs,
            "max_triangle_pairs": config.max_triangle_pairs,
        }
        if config.rigid_contact_max is not None:
            pipeline_kwargs["rigid_contact_max"] = config.rigid_contact_max
        if config.solver == "rigid_sph":
            # The fluid solver owns its contact pipeline. Allocating another
            # unrelated particle/shape penalty-contact buffer scales as N*shapes.
            pipeline_kwargs["soft_contact_max"] = 0
        self._deformable_particles = None
        if config.solver == "rigid_xpbd_sph":
            from ..solvers.rigid_xpbd_sph import fluid_range

            start, count = fluid_range(config, model.particle_count)
            keep = np.ones(model.particle_count, dtype=bool)
            keep[start : start + count] = False
            self._deformable_particles = keep
            # Size the XPBD contact buffer for deformables only, not water.
            particle_shapes = int(
                np.count_nonzero(
                    model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_PARTICLES)
                )
            )
            pipeline_kwargs["soft_contact_max"] = max(
                1024, int(keep.sum()) * particle_shapes
            )
        self._collision_pipeline_kwargs = pipeline_kwargs
        # Launch geometry (block_dim, num_threads, cooperative) is an
        # infrastructure choice only: the kernels retain the same work items,
        # ordering and contact rules. High-register GJK/MPR variants can
        # benefit from smaller blocks.
        self.collision_pipeline = _collision_pipeline(model, config, pipeline_kwargs)
        self._restrict_deformable_pairs()
        self.contacts = self.collision_pipeline.contacts()
        self.control = model.control()
        self.solver = self._build_solver()
        self._pair_margin_overrides = (
            _PairMarginOverrides(model, self.solver)
            if config.solver == "rigid"
            else None
        )
        if self._pair_margin_overrides is not None:
            self._pair_margin_overrides.install(self.solver)
        self._gravity_disabled_body_ids = (
            wp.array(
                gravity_disabled_body_ids,
                dtype=wp.int32,
                device=model.device,
            )
            if gravity_disabled_body_ids
            else None
        )

        self._graph = None
        self._graph_requires_recapture = False
        if (
            config.use_cuda_graph
            and config.cuda_graph_capture_on_init
            and wp.get_device(model.device).is_cuda
        ):
            self.capture_cuda_graph()

    @property
    def state(self):
        return self.state_0

    @property
    def cuda_graph_enabled(self) -> bool:
        """Whether the fixed-substep physics loop was captured on CUDA."""

        return self._graph is not None

    def capture_cuda_graph(
        self,
        *,
        before_substep: Callable[[int], None] | None = None,
        after_substep: Callable[[int], None] | None = None,
    ) -> None:
        """Capture a fixed-shape GPU preparation plus physics tick.

        ``before_substep`` is invoked while constructing the graph. It must
        enqueue stable-shape GPU work only; those launches become part of each
        replay and may not depend on per-tick Python control flow.
        """

        if self._graph is not None:
            raise RuntimeError("CUDA graph has already been captured")
        if self.config.cuda_graph_host_callbacks and before_substep is not None:
            raise ValueError("Live host hooks cannot also be embedded in the graph")
        if self.config.substeps <= 0:
            raise ValueError("CUDA graph capture requires positive configured substeps")
        if before_substep is None and self.config.substeps != 1:
            raise ValueError(
                "standalone CUDA physics graphs capture exactly one substep; "
                "multi-substep capture requires a fixed-shape GPU controller callback"
            )
        device = wp.get_device(self.model.device)
        if not device.is_cuda:
            raise ValueError("CUDA graph capture requires a CUDA simulation device")
        initial_state = self.model.state()
        initial_state.assign(self.state_0)
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            self._simulate(
                self.config.substeps,
                graph_capture=True,
                before_substep=before_substep,
                after_substep=after_substep,
                clear_forces=not self.config.cuda_graph_host_callbacks,
            )
        _instantiate_cuda_graph(capture.graph)
        self._graph = capture.graph
        self._graph_requires_recapture = False
        # Capture executes its kernels once. Restore both buffers so the first
        # replay starts from the authored/reset state.
        self.state_0.assign(initial_state)
        self.state_1.assign(initial_state)
        self.clear_contacts()

    def _restrict_deformable_pairs(self) -> None:
        """Keep WCSPH water out of the XPBD particle/shape candidate launch."""
        if self._deformable_particles is None:
            return
        from ..solvers.rigid_xpbd_sph import restrict_soft_pairs

        restrict_soft_pairs(self.collision_pipeline, self._deformable_particles)

    def _build_solver(self):
        if self.config.solver == "rigid_sph":
            from ..solvers.rigid_sph import RigidSPHSolver

            solver = RigidSPHSolver(self.model, config=self.config)
            solver.external_grid = self.config.use_cuda_graph
            return solver
        if self.config.solver == "rigid_xpbd_sph":
            from ..solvers.rigid_xpbd_sph import RigidXPBDSPHSolver

            solver = RigidXPBDSPHSolver(self.model, config=self.config)
            solver.external_grid = self.config.use_cuda_graph
            return solver
        if self.config.solver == "rigid_xpbd":
            from ..solvers.rigid_xpbd_coupled import RigidXPBDSolver

            return RigidXPBDSolver(self.model, config=self.config)
        if self.config.solver == "xpbd":
            return newton.solvers.SolverXPBD(
                self.model,
                iterations=self.config.iterations,
                joint_linear_relaxation=self.config.xpbd_joint_linear_relaxation,
                joint_angular_relaxation=self.config.xpbd_joint_angular_relaxation,
                rigid_contact_relaxation=self.config.xpbd_rigid_contact_relaxation,
                rigid_contact_con_weighting=self.config.xpbd_rigid_contact_con_weighting,
                angular_damping=self.config.xpbd_angular_damping,
            )
        from ..solvers.rigid_solver import RigidSolver

        return RigidSolver(
            self.model,
            use_native_contacts=self.config.rigid_native_contacts,
            enable_multiccd=self.config.enable_multiccd,
            solver=self.config.constraint_solver,
            integrator=self.config.integrator,
            cone=self.config.cone,
            njmax=self.config.njmax,
            nconmax=self.config.nconmax,
            iterations=self.config.iterations,
            ls_iterations=self.config.ls_iterations,
            impratio=self.config.impratio,
            noslip_iterations=self.config.noslip_iterations,
            noslip_tolerance=self.config.noslip_tolerance,
            block_solve=self.config.block_solve,
        )

    def _simulate(
        self,
        substeps: int,
        *,
        graph_capture: bool,
        before_substep: Callable[[int], None] | None = None,
        after_substep: Callable[[int], None] | None = None,
        clear_forces: bool = True,
    ) -> None:
        copy_last_state = graph_capture and substeps % 2 == 1
        for substep in range(substeps):
            if clear_forces:
                self.state_0.clear_forces()
                self.state_1.clear_forces()
            if before_substep is not None:
                before_substep(substep)
            if self._gravity_disabled_body_ids is not None:
                wp.launch(
                    _cancel_body_gravity,
                    dim=len(self._gravity_disabled_body_ids),
                    inputs=(
                        self._gravity_disabled_body_ids,
                        self.model.body_mass,
                        self.model.body_world,
                        self.model.gravity,
                        self.state_0.body_f,
                    ),
                    device=self.model.device,
                )
            # Coupled native mode still needs fresh Newton particle/shape contacts.
            # rigid ignores these rigid arrays and generates its own rigid pairs;
            # the post-step export below only replaces the rigid contact fields.
            if (
                self.config.solver in {"rigid_xpbd", "rigid_xpbd_sph"}
                or not self.config.rigid_native_contacts
            ):
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.config.dt,
            )
            if self.config.contact_forces or self.config.rigid_native_contacts:
                self.solver.update_contacts(self.contacts)
            if self.config.solver == "xpbd":
                # XPBD advances body poses directly. Keep generalized state in
                # sync so joint queries and snapshots describe that new pose.
                newton.eval_ik(
                    self.model,
                    self.state_1,
                    self.state_1.joint_q,
                    self.state_1.joint_qd,
                )
            if copy_last_state and substep == substeps - 1:
                # A captured graph must keep the same source buffer between
                # launches. Newton explicitly requires assign() for odd parity.
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
            if after_substep is not None:
                after_substep(substep)

    def step(
        self,
        substeps: int,
        *,
        before_substep: Callable[[int], None] | None = None,
    ) -> None:
        if substeps <= 0:
            raise ValueError("substeps must be positive")
        if self._graph_requires_recapture:
            raise RuntimeError(
                "collision shapes changed; recapture the CUDA graph before stepping"
            )
        if self._graph is not None:
            if self.config.cuda_graph_host_callbacks:
                # Keep contact/safety measurement and force hooks at every
                # substep. Only the expensive solver launch sequence is cached.
                # Clear before hooks; clearing inside the graph would erase
                # externally applied forces and soft/rigid coupling.
                prepare = getattr(self.solver, "prepare_substep", None)
                for index in range(substeps):
                    self.state_0.clear_forces()
                    self.state_1.clear_forces()
                    if before_substep is not None:
                        before_substep(index)
                    if prepare is not None:
                        # Eager host work the graph cannot replay (the SPH
                        # spatial hash), from the buffer the graph reads.
                        prepare(self.state_0)
                    wp.capture_launch(self._graph)
                return
            if before_substep is not None:
                raise ValueError(
                    "per-substep callbacks are incompatible with CUDA graph capture"
                )
            if substeps != self.config.substeps:
                raise ValueError(
                    "CUDA graph capture requires step(substeps) to equal "
                    f"configured substeps ({self.config.substeps})"
                )
            wp.capture_launch(self._graph)
        else:
            self._simulate(
                substeps,
                graph_capture=False,
                before_substep=before_substep,
            )

    def env_body_indices(self, env_ids: np.ndarray, num_envs: int) -> np.ndarray:
        if num_envs == 1:
            return np.arange(self.model.body_count, dtype=np.int32)
        worlds = np.asarray(self.model.body_world.numpy(), dtype=np.int32)
        return np.flatnonzero(np.isin(worlds, env_ids)).astype(np.int32)

    def env_joint_indices(
        self, env_ids: np.ndarray, num_envs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if num_envs == 1:
            return (
                np.arange(self.model.joint_coord_count, dtype=np.int32),
                np.arange(self.model.joint_dof_count, dtype=np.int32),
            )

        joint_world = np.asarray(self.model.joint_world.numpy(), dtype=np.int32)
        q_start = np.asarray(self.model.joint_q_start.numpy(), dtype=np.int32)
        qd_start = np.asarray(self.model.joint_qd_start.numpy(), dtype=np.int32)
        q_indices: list[int] = []
        qd_indices: list[int] = []
        for joint_id in np.flatnonzero(np.isin(joint_world, env_ids)):
            q_indices.extend(range(int(q_start[joint_id]), int(q_start[joint_id + 1])))
            qd_indices.extend(
                range(int(qd_start[joint_id]), int(qd_start[joint_id + 1]))
            )
        return np.asarray(q_indices, dtype=np.int32), np.asarray(
            qd_indices, dtype=np.int32
        )

    def env_particle_indices(self, env_ids: np.ndarray, num_envs: int) -> np.ndarray:
        if self.model.particle_count == 0:
            return np.empty(0, dtype=np.int32)
        if num_envs == 1:
            return np.arange(self.model.particle_count, dtype=np.int32)
        worlds = np.asarray(self.model.particle_world.numpy(), dtype=np.int32)
        return np.flatnonzero(np.isin(worlds, env_ids)).astype(np.int32)

    def clear_contacts(self) -> None:
        from ..solvers.collision_pipeline import clear_contacts

        clear_contacts(self.contacts)

    def refresh_collision_shapes(self) -> None:
        """Rebuild the broadphase's cached collidable-shape map after edits."""
        self.collision_pipeline = _collision_pipeline(
            self.model, self.config, self._collision_pipeline_kwargs, refresh=True
        )
        self._restrict_deformable_pairs()
        # Preserve the contacts allocation used by public accessors and viewers.
        self.clear_contacts()
        if self._graph is not None:
            self._graph = None
            self._graph_requires_recapture = True
