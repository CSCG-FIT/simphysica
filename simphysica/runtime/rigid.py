"""Public rigid-body simulation facade."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import newton
import newton.viewer
import numpy as np
import warp as wp

from .checkpoint import (
    CheckpointUnsupportedError,
    SimulationCheckpoint,
    model_fingerprint,
)
from .checkpoint import (
    load_checkpoint as read_checkpoint,
)
from .checkpoint import (
    save_checkpoint as write_checkpoint,
)
from .config import RigidSimulationConfig
from .diagnostics import SimulationDivergedError, inspect_environment_states
from .simulation_world import SimulationWorld
from .state import SimulationState
from .types import (
    BodyStateBatch,
    ContactBatch,
    DeviceContactBuffers,
    JointStateBatch,
    ParticleStateBatch,
    PoseBatch,
    StateSnapshot,
)


@wp.kernel
def _scatter_float32(
    destination: wp.array(dtype=wp.float32),
    indices: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float32),
):
    index = wp.tid()
    destination[indices[index]] = values[index]


def _copy_optional(array, indices: np.ndarray) -> np.ndarray | None:
    if array is None:
        return None
    return np.asarray(array.numpy(), dtype=np.float32)[indices].copy()


def _restore_optional(array, indices: np.ndarray, values: np.ndarray | None) -> None:
    if array is None or values is None:
        if array is not None or values is not None:
            raise ValueError("snapshot and runtime control arrays do not match")
        return
    host = array.numpy()
    host[indices] = values
    array.assign(host)


def _slice_state(array, indices: np.ndarray, *, width: int | None = None) -> np.ndarray:
    if array is None:
        if indices.size:
            raise RuntimeError(
                "model state array is missing for a non-empty index range"
            )
        shape = (0,) if width is None else (0, width)
        return np.empty(shape, dtype=np.float32)
    return np.asarray(array.numpy(), dtype=np.float32)[indices].copy()


def _position_target(control):
    target = getattr(control, "joint_target_q", None)
    return target if target is not None else control.joint_target_pos


def _velocity_target(control):
    target = getattr(control, "joint_target_qd", None)
    return target if target is not None else control.joint_target_vel


class RigidSimulation:
    """Stable lifecycle and state access around one Newton rigid model."""

    def __init__(
        self,
        model: newton.Model,
        *,
        config: RigidSimulationConfig,
        viewer: newton.viewer.ViewerBase | None = None,
    ) -> None:
        self.model = model
        self.config = config
        model_worlds = max(int(getattr(model, "world_count", 1)), 1)
        self._num_envs = config.num_envs or model_worlds
        if self._num_envs > model_worlds:
            raise ValueError(
                f"num_envs={self._num_envs} exceeds model world_count={model_worlds}"
            )
        if config.env_origins is None:
            self._env_origins = np.zeros((self._num_envs, 3), dtype=np.float32)
        else:
            if len(config.env_origins) != self._num_envs:
                raise ValueError("env_origins length must match resolved num_envs")
            self._env_origins = np.asarray(config.env_origins, dtype=np.float32)

        self._viewer = viewer
        if any(
            body_id >= model.body_count for body_id in config.gravity_disabled_body_ids
        ):
            raise ValueError(
                "gravity_disabled_body_ids contains an out-of-range body index"
            )
        self._world = SimulationWorld(
            model,
            config.physics,
            gravity_disabled_body_ids=config.gravity_disabled_body_ids,
        )
        self._time = 0.0
        self._frame = 0
        self._closed = False
        self._failed_env_ids: set[int] = set()
        self._latest_diagnostics = ()
        self._authored_shape_flags = np.asarray(
            model.shape_flags.numpy(), dtype=np.uint32
        ).copy()
        self._joint_limit_lower = np.asarray(
            model.joint_limit_lower.numpy(), dtype=np.float32
        ).copy()
        self._joint_limit_upper = np.asarray(
            model.joint_limit_upper.numpy(), dtype=np.float32
        ).copy()
        self._target_scatter_cache: dict[
            tuple[str, bytes], tuple[wp.array, wp.array]
        ] = {}
        self._target_transfer_count = 0
        self._target_transfer_bytes = 0
        self._state_view = SimulationState(self)
        if viewer is not None:
            configure_environments = getattr(viewer, "configure_environments", None)
            if configure_environments is not None:
                configure_environments(self._num_envs, self._env_origins)
            viewer.set_model(model)
        self._initial_snapshot = self._snapshot(env_ids=None, device="cpu")
        self._latest_diagnostics = self.inspect_environments()
        self._sync_viewer()

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> str:
        return str(self.model.device)

    @property
    def cuda_graph_enabled(self) -> bool:
        """Whether ``step()`` launches the fixed-substep CUDA Graph."""

        return self._world.cuda_graph_enabled

    def capture_cuda_graph(
        self,
        *,
        before_substep: Callable[[int], None] | None = None,
        after_substep: Callable[[int], None] | None = None,
    ) -> None:
        """Capture fixed-shape GPU preparation and physics work for ``step()``.

        The optional callback is evaluated during capture only and must enqueue
        only fixed-shape GPU work. This is the graph-safe counterpart to the
        regular host ``before_substep`` callback. ``after_substep`` similarly
        enqueues graph-safe observations after solved contacts and state are
        available. It can coexist with live host hooks, must not mutate physical
        state, and must keep its buffers alive until the graph is discarded.
        Capture is not a measurement: reset observer accumulators afterwards.
        """

        if self._closed:
            raise RuntimeError("simulation is closed")
        if not self.config.physics.use_cuda_graph:
            raise ValueError("capture_cuda_graph requires physics.use_cuda_graph=True")
        self._world.capture_cuda_graph(
            before_substep=before_substep, after_substep=after_substep
        )

    @property
    def joint_position_buffer(self):
        """Active device-resident generalized position buffer.

        This explicit backend escape hatch is for fixed-shape GPU controllers
        captured with :meth:`capture_cuda_graph`; callers must not retain it
        across a simulation step because Newton swaps state buffers.
        """

        return self._world.state.joint_q

    @property
    def joint_position_target_buffer(self):
        """Device-resident position-control target buffer for GPU controllers."""

        target = _position_target(self._world.control)
        if target is None:
            raise RuntimeError("model does not expose joint position targets")
        return target

    @property
    def env_origins(self) -> np.ndarray:
        return self._env_origins.copy()

    @property
    def state(self) -> SimulationState:
        return self._state_view

    @property
    def viewer(self) -> newton.viewer.ViewerBase | None:
        return self._viewer

    @property
    def time(self) -> float:
        return self._time

    @property
    def frame(self) -> int:
        return self._frame

    @property
    def contacts(self):
        return self._world.contacts

    @property
    def backend_solver(self):
        """The live Newton solver object.

        This is an escape hatch for backend-specific adapters such as
        :class:`simphysica.solvers.rigid_welds.RigidWeldForces`, not a stable
        facade: its type and buffers follow the configured Newton solver.
        """

        return self._world.solver

    def notify_newton_model_changed(self, flags: newton.ModelFlags) -> None:
        """Notify the backend after an explicit edit to the public Newton model.

        This backend-specific escape hatch may synchronize/rebuild native
        buffers. It does not edit state, apply controls, or advance time.
        """
        if not isinstance(flags, newton.ModelFlags):
            raise TypeError("flags must be a newton.ModelFlags value")
        self._world.solver.notify_model_changed(flags)
        if flags & newton.ModelFlags.SHAPE_PROPERTIES:
            self._world.refresh_collision_shapes()
        else:
            self._world.clear_contacts()

    @property
    def failed_env_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._failed_env_ids))

    @property
    def latest_diagnostics(self):
        return self._latest_diagnostics

    @property
    def device_transfer_diagnostics(self) -> dict[str, int]:
        """Host-to-device traffic used for sparse control values."""

        return {
            "joint_target_transfer_count": self._target_transfer_count,
            "joint_target_transfer_bytes": self._target_transfer_bytes,
            "joint_target_scatter_plans": len(self._target_scatter_cache),
        }

    def inspect_environments(self):
        """Return structured health records for every independent world."""

        return inspect_environment_states(
            self.model,
            self._world.state,
            num_envs=self._num_envs,
            env_origins=self._env_origins,
            frame=self._frame,
            max_abs_position=self.config.max_abs_position,
            max_linear_speed=self.config.max_linear_speed,
            max_angular_speed=self.config.max_angular_speed,
            max_joint_limit_violation=self.config.max_joint_limit_violation,
        )

    def _validate_env_ids(self, env_ids) -> np.ndarray:
        if env_ids is None:
            result = np.arange(self._num_envs, dtype=np.int32)
        else:
            result = np.asarray(env_ids, dtype=np.int32).reshape(-1)
        if result.size == 0:
            raise ValueError("env_ids must not be empty")
        if np.unique(result).size != result.size:
            raise ValueError("env_ids must be unique")
        if np.any(result < 0) or np.any(result >= self._num_envs):
            raise IndexError(f"env_ids must be in [0, {self._num_envs})")
        return result

    def _snapshot(self, env_ids=None, device: str = "cpu") -> StateSnapshot:
        if device != "cpu":
            raise ValueError("StateSnapshot currently supports device='cpu' only")
        selected_envs = self._validate_env_ids(env_ids)
        body_indices = self._world.env_body_indices(selected_envs, self._num_envs)
        q_indices, qd_indices = self._world.env_joint_indices(
            selected_envs, self._num_envs
        )
        particle_indices = self._world.env_particle_indices(
            selected_envs, self._num_envs
        )
        state = self._world.state
        position_target = _position_target(self._world.control)
        position_target_indices = (
            q_indices
            if position_target is None
            or position_target.shape[0] == self.model.joint_coord_count
            else qd_indices
        )
        return StateSnapshot(
            env_ids=selected_envs.copy(),
            body_indices=body_indices,
            joint_position_indices=q_indices,
            joint_velocity_indices=qd_indices,
            body_q=_slice_state(state.body_q, body_indices, width=7),
            body_qd=_slice_state(state.body_qd, body_indices, width=6),
            joint_q=_slice_state(state.joint_q, q_indices),
            joint_qd=_slice_state(state.joint_qd, qd_indices),
            particle_indices=particle_indices.copy(),
            particle_q=_slice_state(state.particle_q, particle_indices, width=3),
            particle_qd=_slice_state(state.particle_qd, particle_indices, width=3),
            joint_target_position_indices=position_target_indices.copy(),
            joint_target_position=_copy_optional(
                position_target, position_target_indices
            ),
            joint_target_velocity=_copy_optional(
                _velocity_target(self._world.control), qd_indices
            ),
            joint_force=_copy_optional(self._world.control.joint_f, qd_indices),
            joint_act=_copy_optional(self._world.control.joint_act, qd_indices),
            time=self._time,
            frame=self._frame,
        )

    @staticmethod
    def _snapshot_values(
        requested: np.ndarray, available: np.ndarray, values: np.ndarray, name: str
    ) -> np.ndarray:
        lookup = {int(index): offset for offset, index in enumerate(available)}
        try:
            offsets = [lookup[int(index)] for index in requested]
        except KeyError as error:
            raise ValueError(
                f"snapshot does not contain requested {name} index {error.args[0]}"
            ) from error
        return values[np.asarray(offsets, dtype=np.int32)]

    def reset(
        self,
        env_ids=None,
        snapshot: StateSnapshot | None = None,
    ) -> None:
        selected_envs = self._validate_env_ids(env_ids)
        source = snapshot or self._initial_snapshot
        body_indices = self._world.env_body_indices(selected_envs, self._num_envs)
        q_indices, qd_indices = self._world.env_joint_indices(
            selected_envs, self._num_envs
        )
        particle_indices = self._world.env_particle_indices(
            selected_envs, self._num_envs
        )

        body_q = self._snapshot_values(
            body_indices, source.body_indices, source.body_q, "body"
        )
        body_qd = self._snapshot_values(
            body_indices, source.body_indices, source.body_qd, "body"
        )
        joint_q = self._snapshot_values(
            q_indices,
            source.joint_position_indices,
            source.joint_q,
            "joint position",
        )
        joint_qd = self._snapshot_values(
            qd_indices,
            source.joint_velocity_indices,
            source.joint_qd,
            "joint velocity",
        )
        particle_q = self._snapshot_values(
            particle_indices,
            source.particle_indices,
            source.particle_q,
            "particle",
        )
        particle_qd = self._snapshot_values(
            particle_indices,
            source.particle_indices,
            source.particle_qd,
            "particle velocity",
        )

        for state in (self._world.state_0, self._world.state_1):
            for array, indices, values in (
                (state.body_q, body_indices, body_q),
                (state.body_qd, body_indices, body_qd),
                (state.joint_q, q_indices, joint_q),
                (state.joint_qd, qd_indices, joint_qd),
                (state.particle_q, particle_indices, particle_q),
                (state.particle_qd, particle_indices, particle_qd),
            ):
                if array is None:
                    if indices.size:
                        raise RuntimeError(
                            "model state array is missing for a non-empty reset range"
                        )
                    continue
                host = array.numpy()
                host[indices] = values
                array.assign(host)
            if state.body_f is not None:
                body_forces = state.body_f.numpy()
                body_forces[body_indices] = 0.0
                state.body_f.assign(body_forces)
            if state.particle_f is not None:
                particle_forces = state.particle_f.numpy()
                particle_forces[particle_indices] = 0.0
                state.particle_f.assign(particle_forces)

        position_target = _position_target(self._world.control)
        position_target_indices = (
            q_indices
            if position_target is None
            or position_target.shape[0] == self.model.joint_coord_count
            else qd_indices
        )
        position_values = (
            None
            if source.joint_target_position is None
            else self._snapshot_values(
                position_target_indices,
                source.joint_target_position_indices,
                source.joint_target_position,
                "joint position control",
            )
        )
        _restore_optional(position_target, position_target_indices, position_values)

        for array, values in (
            (_velocity_target(self._world.control), source.joint_target_velocity),
            (self._world.control.joint_f, source.joint_force),
            (self._world.control.joint_act, source.joint_act),
        ):
            selected_values = (
                None
                if values is None
                else self._snapshot_values(
                    qd_indices,
                    source.joint_velocity_indices,
                    values,
                    "joint control",
                )
            )
            _restore_optional(array, qd_indices, selected_values)

        self._world.clear_contacts()
        self._failed_env_ids.difference_update(int(env_id) for env_id in selected_envs)
        if selected_envs.size == self._num_envs:
            self._time = source.time
            self._frame = source.frame
        self._sync_viewer()

    def _checkpoint_warmstart(self):
        solver = self._world.solver
        data = getattr(solver, "rigid_data", None)
        return getattr(data, "qacc_warmstart", None)

    def _check_checkpoint_supported(self) -> None:
        if self._closed:
            raise RuntimeError("simulation is closed")
        solver = self.config.physics.solver
        if solver not in {"xpbd", "rigid"}:
            raise CheckpointUnsupportedError(
                f"checkpointing does not yet support solver {solver!r} with this backend"
            )
        if self.model.particle_count or self.model.tri_count or self.model.tet_count:
            raise CheckpointUnsupportedError(
                "checkpointing does not yet support particle or deformable models"
            )
        if any(source is not None for source in self.model.shape_source):
            raise CheckpointUnsupportedError(
                "checkpointing does not yet support external mesh/heightfield geometry"
            )
        if not np.array_equal(
            self.model.shape_flags.numpy(), self._authored_shape_flags
        ):
            raise CheckpointUnsupportedError(
                "checkpointing does not yet support changed shape activation"
            )
        if solver == "rigid" and self._checkpoint_warmstart() is None:
            raise CheckpointUnsupportedError(
                "Rigid checkpointing requires a qacc_warmstart buffer"
            )

    def capture_checkpoint(self) -> SimulationCheckpoint:
        """Synchronize to CPU and copy one complete, fixed-structure frame."""

        self._check_checkpoint_supported()
        warmstart = self._checkpoint_warmstart()
        return SimulationCheckpoint(
            snapshot=self._snapshot(env_ids=None, device="cpu"),
            model_fingerprint=model_fingerprint(self.model, self.config),
            solver=self.config.physics.solver,
            qacc_warmstart=(
                np.asarray(warmstart.numpy(), dtype=np.float32).copy()
                if warmstart is not None
                else None
            ),
        )

    def save_checkpoint(self, path: str | Path) -> Path:
        """Copy the current frame to CPU and atomically persist it to ``path``."""

        return write_checkpoint(self.capture_checkpoint(), path)

    def restore_checkpoint(self, checkpoint: SimulationCheckpoint) -> None:
        """Validate before restoring both Newton buffers, controls, and clock."""

        self._check_checkpoint_supported()
        if not isinstance(checkpoint, SimulationCheckpoint):
            raise TypeError("checkpoint must be a SimulationCheckpoint")
        if checkpoint.model_fingerprint != model_fingerprint(self.model, self.config):
            raise ValueError("checkpoint model or physics configuration does not match")
        snapshot = checkpoint.snapshot
        expected = self._snapshot(env_ids=None, device="cpu")
        for name in (
            "env_ids",
            "body_indices",
            "joint_position_indices",
            "joint_velocity_indices",
            "particle_indices",
            "joint_target_position_indices",
        ):
            if not np.array_equal(getattr(snapshot, name), getattr(expected, name)):
                raise ValueError(f"checkpoint {name} do not match the runtime")
        for name in (
            "joint_target_position",
            "joint_target_velocity",
            "joint_force",
            "joint_act",
        ):
            if (getattr(snapshot, name) is None) != (getattr(expected, name) is None):
                raise ValueError(
                    f"checkpoint {name} presence does not match the runtime"
                )
        warmstart = self._checkpoint_warmstart()
        if warmstart is not None and checkpoint.qacc_warmstart.shape != warmstart.shape:
            raise ValueError(
                "checkpoint qacc_warmstart shape does not match the runtime"
            )
        self.reset(snapshot=snapshot)
        if warmstart is not None:
            warmstart.assign(checkpoint.qacc_warmstart)
        self._latest_diagnostics = self.inspect_environments()

    def load_checkpoint(self, path: str | Path) -> SimulationCheckpoint:
        """Load and restore a persisted frame into this simulation."""

        checkpoint = read_checkpoint(path)
        self.restore_checkpoint(checkpoint)
        return checkpoint

    def recover(self, env_ids=None) -> None:
        """Reset failed environments and make them eligible for actions again."""

        selected = self.failed_env_ids if env_ids is None else env_ids
        if len(selected) == 0:
            return
        self.reset(selected)

    def adopt_current_state_as_reset(
        self, *, reset_clock: bool = True
    ) -> StateSnapshot:
        """Promote the current full state to the default reset baseline.

        This is useful after deterministic scene-settling steps. The returned
        snapshot and future ``reset()`` calls contain physical and control
        buffers from the settled state. By default the episode clock is rebased
        to zero without advancing physics again.
        """

        if self._closed:
            raise RuntimeError("simulation is closed")
        snapshot = self._snapshot(env_ids=None, device="cpu")
        if reset_clock:
            snapshot = replace(snapshot, time=0.0, frame=0)
        self._initial_snapshot = snapshot
        self.reset(snapshot=snapshot)
        return snapshot

    def _sync_viewer(self) -> None:
        if self._viewer is None:
            return
        set_metadata = getattr(self._viewer, "set_physics_metadata", None)
        if set_metadata is not None:
            set_metadata(self._frame, self._time)
        sync_mounts = getattr(self._viewer, "sync_camera_mounts", None)
        if sync_mounts is not None:
            sync_mounts(self._world.state)

    def _joint_id_matrix(self, joint_ids, env_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(joint_ids, dtype=np.int32)
        if ids.ndim == 1:
            if env_ids.size != 1:
                raise ValueError(
                    "joint_ids must have shape [E, J] when selecting multiple environments"
                )
            ids = ids[None, :]
        if ids.ndim != 2 or ids.shape[0] != env_ids.size:
            raise ValueError("joint_ids must have shape [E, J]")
        if np.any(ids < 0) or np.any(ids >= self.model.joint_dof_count):
            raise IndexError("joint target index is out of range")
        return ids

    def _coordinate_ids_from_dofs(self, ids: np.ndarray) -> np.ndarray:
        mapping = np.full(self.model.joint_dof_count, -1, dtype=np.int32)
        q_start = np.asarray(self.model.joint_q_start.numpy(), dtype=np.int32)
        qd_start = np.asarray(self.model.joint_qd_start.numpy(), dtype=np.int32)
        for joint in range(self.model.joint_count):
            q_count = int(q_start[joint + 1] - q_start[joint])
            qd_count = int(qd_start[joint + 1] - qd_start[joint])
            if q_count == qd_count == 1:
                mapping[qd_start[joint]] = q_start[joint]
        result = mapping[ids]
        if np.any(result < 0):
            raise ValueError(
                "position_ids are required for joint targets that are not 1-DoF"
            )
        return result

    def set_joint_targets(
        self,
        joint_ids,
        position,
        velocity=None,
        env_ids=None,
        *,
        position_ids=None,
        enforce_limits: bool = True,
    ) -> None:
        selected_envs = self._validate_env_ids(env_ids)
        ids = self._joint_id_matrix(joint_ids, selected_envs)
        positions = np.asarray(position, dtype=np.float32)
        if positions.ndim == 1 and selected_envs.size == 1:
            positions = positions[None, :]
        if positions.shape != ids.shape:
            raise ValueError(
                f"position shape {positions.shape} does not match joint_ids {ids.shape}"
            )
        if not np.isfinite(positions).all():
            raise ValueError("joint position targets must be finite")

        if enforce_limits and self.config.enforce_joint_limits:
            lower = self._joint_limit_lower[ids]
            upper = self._joint_limit_upper[ids]
            tolerance = self.config.joint_limit_tolerance
            if np.any(positions < lower - tolerance) or np.any(
                positions > upper + tolerance
            ):
                raise ValueError("joint position target exceeds a model joint limit")

        target_position = _position_target(self._world.control)
        if target_position is None:
            raise RuntimeError("model does not expose joint position targets")
        if target_position.shape[0] == self.model.joint_coord_count:
            target_ids = (
                self._coordinate_ids_from_dofs(ids)
                if position_ids is None
                else np.asarray(position_ids, dtype=np.int32)
            )
            if target_ids.ndim == 1 and selected_envs.size == 1:
                target_ids = target_ids[None, :]
            if target_ids.shape != ids.shape:
                raise ValueError("position_ids must have the same shape as joint_ids")
            if np.any(target_ids < 0) or np.any(
                target_ids >= self.model.joint_coord_count
            ):
                raise IndexError("joint position target index is out of range")
        else:
            target_ids = ids
        self._scatter_joint_targets(
            "position",
            target_position,
            target_ids.reshape(-1),
            positions.reshape(-1),
        )

        if velocity is not None:
            velocities = np.asarray(velocity, dtype=np.float32)
            if velocities.ndim == 1 and selected_envs.size == 1:
                velocities = velocities[None, :]
            if velocities.shape != ids.shape:
                raise ValueError(
                    f"velocity shape {velocities.shape} does not match joint_ids {ids.shape}"
                )
            if not np.isfinite(velocities).all():
                raise ValueError("joint velocity targets must be finite")
            target_velocity = _velocity_target(self._world.control)
            if target_velocity is None:
                raise RuntimeError("model does not expose joint velocity targets")
            self._scatter_joint_targets(
                "velocity",
                target_velocity,
                ids.reshape(-1),
                velocities.reshape(-1),
            )

    def _scatter_joint_targets(
        self,
        kind: str,
        destination,
        indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        contiguous_ids = np.ascontiguousarray(indices, dtype=np.int32)
        contiguous_values = np.ascontiguousarray(values, dtype=np.float32)
        key = (kind, contiguous_ids.tobytes())
        staging = self._target_scatter_cache.get(key)
        if staging is None:
            staging = (
                wp.array(contiguous_ids, dtype=wp.int32, device=self.model.device),
                wp.empty(
                    contiguous_values.size, dtype=wp.float32, device=self.model.device
                ),
            )
            self._target_scatter_cache[key] = staging
        device_ids, device_values = staging
        device_values.assign(contiguous_values)
        wp.launch(
            _scatter_float32,
            dim=contiguous_values.size,
            inputs=(destination, device_ids, device_values),
            device=self.model.device,
        )
        self._target_transfer_count += 1
        self._target_transfer_bytes += contiguous_values.nbytes

    def set_joint_targets_device(
        self,
        position_target_ids: wp.array,
        position: wp.array,
        *,
        velocity_target_ids: wp.array | None = None,
        velocity: wp.array | None = None,
    ) -> None:
        """Scatter resident device targets without a host round trip.

        Position IDs address the runtime's native position-target buffer. On
        Newton versions using coordinate-layout targets these are q indices;
        otherwise they are qd indices. Callers obtain those stable mappings
        from their compiled scene handles.
        """

        if self._closed:
            raise RuntimeError("simulation is closed")
        target_position = _position_target(self._world.control)
        pairs = [(target_position, position_target_ids, position)]
        if (velocity_target_ids is None) != (velocity is None):
            raise ValueError(
                "velocity_target_ids and velocity must be supplied together"
            )
        if velocity is not None:
            pairs.append(
                (_velocity_target(self._world.control), velocity_target_ids, velocity)
            )
        for destination, indices, values in pairs:
            if destination is None:
                raise RuntimeError(
                    "model does not expose the requested joint target buffer"
                )
            if indices.dtype != wp.int32 or values.dtype != wp.float32:
                raise TypeError(
                    "device target indices must be int32 and values must be float32"
                )
            if indices.ndim != 1 or values.ndim != 1 or indices.size != values.size:
                raise ValueError(
                    "device target arrays must be one-dimensional with equal size"
                )
            if (
                indices.device != destination.device
                or values.device != destination.device
            ):
                raise ValueError(
                    "device target arrays must reside on the simulation device"
                )
            wp.launch(
                _scatter_float32,
                dim=values.size,
                inputs=(destination, indices, values),
                device=self.model.device,
            )

    def teleport_joints(
        self,
        joint_ids,
        *,
        position,
        velocity=None,
        env_ids=None,
        position_ids=None,
        enforce_limits: bool = True,
    ) -> None:
        """Prescribe selected generalized coordinates in both state buffers."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        selected_envs = self._validate_env_ids(env_ids)
        velocity_ids = self._joint_id_matrix(joint_ids, selected_envs)
        coordinate_ids = (
            self._coordinate_ids_from_dofs(velocity_ids)
            if position_ids is None
            else np.asarray(position_ids, dtype=np.int32)
        )
        if coordinate_ids.ndim == 1 and selected_envs.size == 1:
            coordinate_ids = coordinate_ids[None, :]
        if coordinate_ids.shape != velocity_ids.shape:
            raise ValueError("position_ids must have the same shape as joint_ids")
        if np.any(coordinate_ids < 0) or np.any(
            coordinate_ids >= self.model.joint_coord_count
        ):
            raise IndexError("joint position index is out of range")

        positions = np.asarray(position, dtype=np.float32)
        if positions.ndim == 1 and selected_envs.size == 1:
            positions = positions[None, :]
        if positions.shape != velocity_ids.shape or not np.isfinite(positions).all():
            raise ValueError(f"position must be finite with shape {velocity_ids.shape}")
        if velocity is None:
            velocities = np.zeros_like(positions)
        else:
            velocities = np.asarray(velocity, dtype=np.float32)
            if velocities.ndim == 1 and selected_envs.size == 1:
                velocities = velocities[None, :]
            if (
                velocities.shape != velocity_ids.shape
                or not np.isfinite(velocities).all()
            ):
                raise ValueError(
                    f"velocity must be finite with shape {velocity_ids.shape}"
                )

        self.set_joint_targets(
            velocity_ids,
            positions,
            velocity=velocities,
            env_ids=selected_envs,
            position_ids=coordinate_ids,
            enforce_limits=enforce_limits,
        )
        flat_coordinate_ids = coordinate_ids.reshape(-1)
        flat_velocity_ids = velocity_ids.reshape(-1)
        for state in (self._world.state_0, self._world.state_1):
            joint_q = state.joint_q.numpy()
            joint_qd = state.joint_qd.numpy()
            joint_q[flat_coordinate_ids] = positions.reshape(-1)
            joint_qd[flat_velocity_ids] = velocities.reshape(-1)
            state.joint_q.assign(joint_q)
            state.joint_qd.assign(joint_qd)
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        self._world.clear_contacts()
        self._sync_viewer()

    def teleport_bodies(
        self,
        body_ids,
        *,
        body_q=None,
        body_qd=None,
        env_ids=None,
    ) -> None:
        """Set selected body state in both runtime buffers without stepping.

        ``body_q`` uses Newton's ``[x, y, z, qx, qy, qz, qw]`` layout and
        ``body_qd`` uses ``[vx, vy, vz, wx, wy, wz]``. This low-level method is
        intended for episode-boundary placement and fixed-topology object
        pools. It does not rewrite articulation coordinates.
        """

        if self._closed:
            raise RuntimeError("simulation is closed")
        selected_envs = self._validate_env_ids(env_ids)
        ids = self._body_id_matrix(body_ids, selected_envs)
        if body_q is None and body_qd is None:
            raise ValueError("body_q or body_qd must be supplied")

        updates = []
        for name, value, width in (("body_q", body_q, 7), ("body_qd", body_qd, 6)):
            if value is None:
                continue
            values = np.asarray(value, dtype=np.float32)
            if values.ndim == 2 and selected_envs.size == 1:
                values = values[None, ...]
            expected = (*ids.shape, width)
            if values.shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {values.shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite")
            if name == "body_q":
                norm = np.linalg.norm(values[..., 3:7], axis=-1)
                if np.any(norm < 1.0e-8):
                    raise ValueError("body_q contains a zero-length quaternion")
                values = values.copy()
                values[..., 3:7] /= norm[..., None]
            updates.append((name, values))

        flat_ids = ids.reshape(-1)
        for state in (self._world.state_0, self._world.state_1):
            for name, values in updates:
                array = getattr(state, name)
                host = array.numpy()
                host[flat_ids] = values.reshape((-1, values.shape[-1]))
                array.assign(host)
        self._world.clear_contacts()
        self._latest_diagnostics = self.inspect_environments()
        self._sync_viewer()

    def set_bodies_kinematic(self, body_ids, kinematic: bool = True) -> None:
        """Toggle selected bodies between dynamic and prescribed motion."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        ids = np.asarray(body_ids, dtype=np.int32).reshape(-1)
        if ids.size == 0 or np.unique(ids).size != ids.size:
            raise ValueError("body_ids must contain at least one unique index")
        if np.any(ids < 0) or np.any(ids >= self.model.body_count):
            raise IndexError("body index is out of range")
        flags = np.asarray(self.model.body_flags.numpy(), dtype=np.int32)
        kinematic_flag = int(newton.BodyFlags.KINEMATIC)
        dynamic_flag = int(newton.BodyFlags.DYNAMIC)
        if kinematic:
            flags[ids] = (flags[ids] & ~dynamic_flag) | kinematic_flag
        else:
            # Authored kinematic bodies have no DYNAMIC bit to restore by
            # merely clearing KINEMATIC. Newton requires exactly one mode.
            flags[ids] = (flags[ids] & ~kinematic_flag) | dynamic_flag
        self.model.body_flags.assign(flags)
        self._world.solver.notify_model_changed(
            int(
                newton.ModelFlags.BODY_PROPERTIES
                | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
            )
        )
        self._world.clear_contacts()

    def get_particle_state(self, particle_ids=None, env_ids=None) -> ParticleStateBatch:
        """Read deformable particles without exposing the active state buffer."""

        selected_envs = self._validate_env_ids(env_ids)
        ids = self._particle_id_matrix(particle_ids, selected_envs)
        state = self._world.state
        return ParticleStateBatch(
            position=np.asarray(state.particle_q.numpy(), dtype=np.float32)[ids].copy(),
            velocity=np.asarray(state.particle_qd.numpy(), dtype=np.float32)[
                ids
            ].copy(),
            particle_ids=ids.copy(),
            env_ids=selected_envs,
        )

    def teleport_particles(
        self,
        particle_ids,
        *,
        position=None,
        velocity=None,
        env_ids=None,
    ) -> None:
        """Set selected deformable particles in both state buffers."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        selected_envs = self._validate_env_ids(env_ids)
        ids = self._particle_id_matrix(particle_ids, selected_envs)
        if position is None and velocity is None:
            raise ValueError("position or velocity must be supplied")
        updates = []
        for name, value in (("particle_q", position), ("particle_qd", velocity)):
            if value is None:
                continue
            values = np.asarray(value, dtype=np.float32)
            if values.ndim == 2 and selected_envs.size == 1:
                values = values[None, ...]
            expected = (*ids.shape, 3)
            if values.shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {values.shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite")
            updates.append((name, values))
        flat_ids = ids.reshape(-1)
        for state in (self._world.state_0, self._world.state_1):
            for name, values in updates:
                array = getattr(state, name)
                host = array.numpy()
                host[flat_ids] = values.reshape((-1, 3))
                array.assign(host)
            if state.particle_f is not None:
                forces = state.particle_f.numpy()
                forces[flat_ids] = 0.0
                state.particle_f.assign(forces)
        self._world.clear_contacts()
        self._latest_diagnostics = self.inspect_environments()
        self._sync_viewer()

    def sync_particle_range(
        self,
        particle_start: int,
        position: wp.array,
        velocity: wp.array,
    ) -> None:
        """Copy device-resident vec3 particle state into both runtime buffers."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        if position.dtype != wp.vec3 or velocity.dtype != wp.vec3:
            raise TypeError("position and velocity must be Warp vec3 arrays")
        if len(position) != len(velocity):
            raise ValueError("position and velocity lengths must match")
        count = len(position)
        if particle_start < 0 or particle_start + count > self.model.particle_count:
            raise IndexError("particle range is outside the model")
        model_device = wp.get_device(self.model.device)
        if (
            wp.get_device(position.device) != model_device
            or wp.get_device(velocity.device) != model_device
        ):
            raise ValueError("particle arrays must reside on the simulation device")
        for state in (self._world.state_0, self._world.state_1):
            wp.copy(state.particle_q, position, dest_offset=particle_start, count=count)
            wp.copy(
                state.particle_qd,
                velocity,
                dest_offset=particle_start,
                count=count,
            )

    def update_contacts(self):
        """Refresh contacts for the current state and return Newton's buffers."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        self._world.collision_pipeline.collide(self._world.state, self._world.contacts)
        return self._world.contacts

    def _particle_id_matrix(self, particle_ids, env_ids: np.ndarray) -> np.ndarray:
        if particle_ids is not None:
            ids = np.asarray(particle_ids, dtype=np.int32)
            if ids.ndim == 1:
                if env_ids.size != 1:
                    raise ValueError(
                        "particle_ids must have shape [E, P] for multiple environments"
                    )
                ids = ids[None, :]
            if ids.ndim != 2 or ids.shape[0] != env_ids.size:
                raise ValueError("particle_ids must have shape [E, P]")
        else:
            rows = [
                self._world.env_particle_indices(
                    np.asarray([env_id], dtype=np.int32), self._num_envs
                )
                for env_id in env_ids
            ]
            if len({row.size for row in rows}) != 1:
                raise ValueError("selected environments have different particle counts")
            ids = np.stack(rows)
        if np.any(ids < 0) or np.any(ids >= self.model.particle_count):
            raise IndexError("particle index is out of range")
        return ids

    def set_shapes_active(self, shape_ids, active: bool) -> None:
        """Enable or disable authored collision and visibility flags."""

        if self._closed:
            raise RuntimeError("simulation is closed")
        ids = np.asarray(shape_ids, dtype=np.int32).reshape(-1)
        if ids.size == 0:
            return
        if np.unique(ids).size != ids.size:
            raise ValueError("shape_ids must be unique")
        if np.any(ids < 0) or np.any(ids >= self.model.shape_count):
            raise IndexError("shape index is out of range")
        flags = np.asarray(self.model.shape_flags.numpy(), dtype=np.uint32)
        if active:
            flags[ids] = self._authored_shape_flags[ids]
        else:
            disabled = int(
                newton.ShapeFlags.VISIBLE
                | newton.ShapeFlags.COLLIDE_SHAPES
                | newton.ShapeFlags.COLLIDE_PARTICLES
                | newton.ShapeFlags.HYDROELASTIC
            )
            flags[ids] &= np.uint32(np.iinfo(np.uint32).max ^ disabled)
        self.model.shape_flags.assign(flags)
        self.notify_newton_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def step(
        self,
        substeps: int = 1,
        *,
        before_substep: Callable[[int], None] | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("simulation is closed")
        self._world.step(substeps, before_substep=before_substep)
        self._time += self.config.physics.dt * substeps
        self._frame += 1
        should_run_diagnostics = (
            self.config.diagnostics_interval > 0
            and self._frame % self.config.diagnostics_interval == 0
        )
        if should_run_diagnostics:
            contact_count = getattr(self.contacts, "rigid_contact_count", None)
            contact_capacity = int(getattr(self.contacts, "rigid_contact_max", 0) or 0)
            if contact_count is not None and contact_capacity:
                generated_contacts = int(
                    np.asarray(contact_count.numpy()).reshape(-1)[0]
                )
                if generated_contacts > contact_capacity:
                    raise SimulationDivergedError(
                        "rigid contact capacity exceeded at frame "
                        f"{self._frame}: {generated_contacts} > {contact_capacity}; "
                        "increase PhysicsConfig.rigid_contact_max"
                    )
        if should_run_diagnostics and self.config.check_finite:
            diagnostics = self.inspect_environments()
            self._latest_diagnostics = diagnostics
            failed = [record.env_id for record in diagnostics if not record.stable]
            if failed and self.config.failure_mode == "raise":
                details = "; ".join(
                    f"env {record.env_id}: {', '.join(record.issues)}"
                    for record in diagnostics
                    if not record.stable
                )
                raise SimulationDivergedError(
                    f"unstable state at frame {self._frame}: {details}"
                )
            if failed:
                self.reset(failed)
                self._failed_env_ids.update(failed)
        self._sync_viewer()

    def _body_id_matrix(self, body_ids, env_ids: np.ndarray) -> np.ndarray:
        if body_ids is not None:
            ids = np.asarray(body_ids, dtype=np.int32)
            if ids.ndim == 1:
                if env_ids.size != 1:
                    raise ValueError(
                        "body_ids must have shape [E, N] for multiple environments"
                    )
                ids = ids[None, :]
            if ids.ndim != 2 or ids.shape[0] != env_ids.size:
                raise ValueError("body_ids must have shape [E, N]")
        else:
            rows = [
                self._world.env_body_indices(
                    np.asarray([env_id], dtype=np.int32), self._num_envs
                )
                for env_id in env_ids
            ]
            if len({row.size for row in rows}) != 1:
                raise ValueError("selected environments have different body counts")
            ids = np.stack(rows)
        if np.any(ids < 0) or np.any(ids >= self.model.body_count):
            raise IndexError("body index is out of range")
        return ids

    def get_body_state(self, body_ids=None, env_ids=None) -> BodyStateBatch:
        selected_envs = self._validate_env_ids(env_ids)
        ids = self._body_id_matrix(body_ids, selected_envs)
        q = np.asarray(self._world.state.body_q.numpy(), dtype=np.float32)[ids]
        qd = np.asarray(self._world.state.body_qd.numpy(), dtype=np.float32)[ids]
        return BodyStateBatch(
            position=q[..., :3].copy(),
            orientation=q[..., 3:7].copy(),
            linear_velocity=qd[..., :3].copy(),
            angular_velocity=qd[..., 3:6].copy(),
            body_ids=ids.copy(),
            env_ids=selected_envs,
            parent_wrench=(
                np.asarray(self._world.state.body_parent_f.numpy(), dtype=np.float32)[
                    ids
                ].copy()
                if self.config.physics.joint_reactions
                else None
            ),
        )

    def get_joint_state(
        self,
        joint_ids=None,
        env_ids=None,
        *,
        position_ids=None,
    ) -> JointStateBatch:
        """Return state using explicit DoF and coordinate index mappings.

        ``joint_ids`` are Newton DoF indices, which are also used for controls
        and velocities. ``position_ids`` are the corresponding coordinate
        indices. The two differ after a free joint because it has seven
        coordinates but six DoFs. For simple models they are identical and
        ``position_ids`` may be omitted.
        """

        selected_envs = self._validate_env_ids(env_ids)
        if joint_ids is None:
            if selected_envs.size != 1:
                raise ValueError("joint_ids are required for multiple environments")
            ids = np.arange(
                min(self.model.joint_coord_count, self.model.joint_dof_count),
                dtype=np.int32,
            )[None, :]
        else:
            ids = self._joint_id_matrix(joint_ids, selected_envs)
        if position_ids is None:
            q_ids = ids
        else:
            q_ids = np.asarray(position_ids, dtype=np.int32)
            if q_ids.ndim == 1 and selected_envs.size == 1:
                q_ids = q_ids[None, :]
            if q_ids.shape != ids.shape:
                raise ValueError("position_ids must have the same shape as joint_ids")
        if np.any(q_ids < 0) or np.any(q_ids >= self.model.joint_coord_count):
            raise IndexError("joint position index is out of range")
        q = np.asarray(self._world.state.joint_q.numpy(), dtype=np.float32)[q_ids]
        qd = np.asarray(self._world.state.joint_qd.numpy(), dtype=np.float32)[ids]
        return JointStateBatch(
            position=q.copy(),
            velocity=qd.copy(),
            joint_ids=ids.copy(),
            env_ids=selected_envs,
        )

    def get_link_pose(self, body_ids, env_ids=None) -> PoseBatch:
        body_state = self.get_body_state(body_ids=body_ids, env_ids=env_ids)
        return PoseBatch(
            position=body_state.position,
            orientation=body_state.orientation,
            body_ids=body_state.body_ids,
            env_ids=body_state.env_ids,
        )

    def get_contact_buffers(self) -> DeviceContactBuffers:
        """Return borrowed contact arrays without copying or synchronizing.

        Suitable for fixed-capacity GPU reductions inside ``after_substep``
        graph observers. Use :meth:`get_contacts` for an owned CPU snapshot.
        """
        contacts = self._world.contacts
        return DeviceContactBuffers(
            count=contacts.rigid_contact_count,
            shape0=contacts.rigid_contact_shape0,
            shape1=contacts.rigid_contact_shape1,
            force=contacts.force if self.config.physics.contact_forces else None,
            capacity=int(contacts.rigid_contact_max),
        )

    def get_coupling_wrench_buffer(self) -> wp.array | None:
        """Borrow world-space per-body float32 [force, torque] in N/Nm.

        No transfer or synchronization. The buffer is overwritten every substep;
        consumers must not modify it. Returns None for uncoupled backends.
        """
        getter = getattr(self._world.solver, "get_coupling_wrenches", None)
        return None if getter is None else getter()

    def get_coupling_wrenches(self) -> np.ndarray | None:
        """World-space net soft-to-rigid body loads, in N/Nm, when supported."""
        value = self.get_coupling_wrench_buffer()
        if value is None:
            return None
        result = np.asarray(value.numpy(), dtype=np.float32)
        if result.shape != (self.model.body_count, 6):
            raise RuntimeError("Coupled solver must return one spatial wrench per body")
        return result.copy()

    def get_fluid_diagnostics(self) -> dict | None:
        """Read fluid summary statistics (synchronizes device data to the CPU)."""
        getter = getattr(self._world.solver, "get_fluid_diagnostics", None)
        return None if getter is None else getter()

    def get_contacts(self, env_ids=None) -> ContactBatch:
        """Copy active contacts to CPU; this call synchronizes the device.

        Only the active prefix is transferred, never unused contact capacity.
        """
        selected_envs = self._validate_env_ids(env_ids)
        contacts = self._world.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        if count < 0 or count > contacts.rigid_contact_max:
            raise SimulationDivergedError(
                f"rigid contact capacity exceeded: {count} / {contacts.rigid_contact_max}"
            )
        if count == 0:
            return ContactBatch(
                shape0=np.empty(0, dtype=np.int32),
                shape1=np.empty(0, dtype=np.int32),
                point0=np.empty((0, 3), dtype=np.float32),
                point1=np.empty((0, 3), dtype=np.float32),
                normal=np.empty((0, 3), dtype=np.float32),
                env_ids=np.empty(0, dtype=np.int32),
                force=(
                    np.empty((0, 6), dtype=np.float32)
                    if self.config.physics.contact_forces
                    else None
                ),
            )
        shape0 = np.asarray(
            contacts.rigid_contact_shape0[:count].numpy(), dtype=np.int32
        )
        shape1 = np.asarray(
            contacts.rigid_contact_shape1[:count].numpy(), dtype=np.int32
        )
        point0 = np.asarray(
            contacts.rigid_contact_point0[:count].numpy(), dtype=np.float32
        )
        point1 = np.asarray(
            contacts.rigid_contact_point1[:count].numpy(), dtype=np.float32
        )
        normal = np.asarray(
            contacts.rigid_contact_normal[:count].numpy(), dtype=np.float32
        )

        if self._num_envs == 1:
            contact_envs = np.zeros(count, dtype=np.int32)
            mask = np.ones(count, dtype=bool)
        else:
            shape_world = np.asarray(self.model.shape_world.numpy(), dtype=np.int32)
            contact_envs = np.full(count, -1, dtype=np.int32)
            valid0 = shape0 >= 0
            valid1 = shape1 >= 0
            contact_envs[valid0] = shape_world[shape0[valid0]]
            only1 = (contact_envs < 0) & valid1
            contact_envs[only1] = shape_world[shape1[only1]]
            mask = np.isin(contact_envs, selected_envs)
        return ContactBatch(
            shape0=shape0[mask].copy(),
            shape1=shape1[mask].copy(),
            point0=point0[mask].copy(),
            point1=point1[mask].copy(),
            normal=normal[mask].copy(),
            env_ids=contact_envs[mask].copy(),
            force=(
                np.asarray(contacts.force[:count].numpy(), dtype=np.float32)[
                    mask
                ].copy()
                if self.config.physics.contact_forces
                else None
            ),
        )

    def render(self, viewer: newton.viewer.ViewerBase | None = None) -> None:
        output = self._viewer if viewer is None else viewer
        if output is None:
            return
        output.begin_frame(self._time)
        output.log_state(self._world.state)
        output.log_contacts(self._world.contacts, self._world.state)
        output.end_frame()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._viewer is not None:
            self._viewer.close()
