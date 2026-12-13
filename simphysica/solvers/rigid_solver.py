"""Local rigid-body solver operating on Newton Model/State I/O containers."""

from __future__ import annotations

from contextlib import contextmanager

import warp as wp

from . import rigid_bridge as bridge
from . import rigid_kinematics
from .kinematics import prepare_articulation_fk
from .rigid_compiler import compile_newton_model, sync_model_properties
from .rigid_step import RigidStep, UnsupportedModelError
from .rigid_types import EqType


class RigidSolver:
    """Compiled rigid-body solver backed by local Warp kernels."""

    EqType = EqType

    def __init__(
        self,
        model,
        *,
        separate_worlds: bool | None = None,
        njmax: int | None = None,
        nconmax: int | None = None,
        njmax_per_world: int | None = None,
        nconmax_per_world: int | None = None,
        iterations: int = 20,
        ls_iterations: int = 10,
        solver: str | int = "newton",
        integrator: str | int = "implicitfast",
        cone: str | int = "elliptic",
        impratio: float = 1.0,
        use_native_contacts: bool = True,
        disable_contacts: bool = False,
        enable_multiccd: bool = False,
        update_data_interval: int = 1,
        noslip_iterations: int = 0,
        noslip_tolerance: float = 1e-6,
        block_solve: bool = False,
        default_actuator_gear: float | None = None,
        actuator_gears: dict[int, float] | None = None,
        ls_parallel: bool = False,
        deterministic: bool | None = None,
        deterministic_max_records: int | None = None,
        state=None,
    ) -> None:
        self.model = model
        self._deterministic = (
            wp.config.deterministic if deterministic is None else bool(deterministic)
        )
        self._deterministic_max_records = (
            wp.config.deterministic_max_records
            if deterministic_max_records is None
            else int(deterministic_max_records)
        )
        self.update_data_interval = int(update_data_interval)
        self.use_native_contacts = bool(use_native_contacts)
        self._step = 0

        eff_nconmax = nconmax
        if eff_nconmax is None and nconmax_per_world is not None:
            eff_nconmax = int(nconmax_per_world) * max(1, int(model.world_count))
        eff_njmax = njmax
        if eff_njmax is None and njmax_per_world is not None:
            eff_njmax = int(njmax_per_world) * max(1, int(model.world_count))

        compiled = compile_newton_model(
            model,
            state=state,
            separate_worlds=separate_worlds,
            njmax=eff_njmax,
            nconmax=eff_nconmax,
            iterations=iterations,
            ls_iterations=ls_iterations,
            solver=solver,
            integrator=integrator,
            cone=cone,
            impratio=impratio,
            use_native_contacts=use_native_contacts,
            disable_contacts=disable_contacts,
            enable_multiccd=enable_multiccd,
            noslip_iterations=noslip_iterations,
            noslip_tolerance=noslip_tolerance,
        )
        self._compiled = compiled
        self.rigid_model = compiled.rigid_model
        self.rigid_data = compiled.rigid_data
        self.rigid_body_to_model = compiled.rigid_body_to_model
        self.rigid_geom_to_shape = compiled.rigid_geom_to_shape
        self.shape_to_rigid_geom = compiled.shape_to_rigid_geom
        self.rigid_jnt_to_dof = compiled.rigid_jnt_to_dof
        self.rigid_dof_to_model_dof = compiled.rigid_dof_to_model_dof
        self.newton_dof_to_body = compiled.newton_dof_to_body
        self.rigid_q_start = compiled.rigid_q_start
        self.rigid_qd_start = compiled.rigid_qd_start
        self.body_free_qd_start = compiled.body_free_qd_start
        self.rigid_actuator_ctrl_source = compiled.rigid_actuator_ctrl_source
        self.rigid_actuator_to_model_idx = compiled.rigid_actuator_to_model_idx
        self.rigid_actuator_to_model_target_q_idx = (
            compiled.rigid_actuator_to_model_target_q_idx
        )
        self.rigid_actuator_to_target_q_axis_idx = (
            compiled.rigid_actuator_to_target_q_axis_idx
        )
        self.rigid_actuator_to_model_ball_jnt = (
            compiled.rigid_actuator_to_model_ball_jnt
        )
        self.rigid_eq_to_model_eq = compiled.rigid_eq_to_model_eq
        self.rigid_eq_to_model_mimic = compiled.rigid_eq_to_model_mimic
        self.rigid_body_is_kinematic = compiled.rigid_body_is_kinematic
        self._total_loop_joint_coords = compiled.total_loop_joint_coords

        # Contact packing cache owned by rigid_bridge.pack_contacts.
        self._contact_tid_to_cid = None
        self._last_contact_generation = wp.array(
            [-1], dtype=wp.int32, device=model.device
        )
        self._last_nacon_count = wp.zeros(1, dtype=wp.int32, device=model.device)
        self._last_contacts_id = None
        self._last_rigid_contact_max = -1
        self._last_naconmax = -1

        # Topology checks read device arrays: decide before any graph capture.
        if self._local_fk() is None:
            raise UnsupportedModelError(
                "joint types outside fixed/revolute/prismatic/free/D6 with at "
                "most one rotation"
            )
        self._local_control = bridge.supports_control(self)
        if not self._local_control:
            raise UnsupportedModelError("ball-joint axis actuator targets")

        # Populate initial coordinates and forward kinematics from model/state.
        with wp.ScopedDevice(model.device):
            if model.joint_count > 0:
                bridge.update_rigid_coordinates(self, model, state, self.rigid_data)
            rigid_kinematics.kinematics(self.rigid_model, self.rigid_data)

        # Validates the compiled model and owns every substep workspace.
        self._rigid_step = RigidStep(
            self.rigid_model,
            self.rigid_data,
            kinematic=(
                self.rigid_dof_to_model_dof,
                self.newton_dof_to_body,
                self.model.body_flags,
            ),
            block_solve=block_solve,
        )

    def _local_fk(self):
        if "_bridge_fk" not in self.__dict__:
            supported = bridge.supports_coordinates(self.model)
            self._bridge_fk = prepare_articulation_fk(self.model) if supported else None
        return self._bridge_fk

    @contextmanager
    def _scoped_deterministic_config(self):
        mode, records = wp.config.deterministic, wp.config.deterministic_max_records
        try:
            wp.config.deterministic = self._deterministic
            wp.config.deterministic_max_records = self._deterministic_max_records
            yield
        finally:
            wp.config.deterministic = mode
            wp.config.deterministic_max_records = records

    def _enable_rne_postconstraint(self, state_out):
        m = self.rigid_model
        if m.sensor_rne_postconstraint:
            return
        if state_out.body_qdd is not None or state_out.body_parent_f is not None:
            m.sensor_rne_postconstraint = True

    def notify_model_changed(self, flags: int) -> None:
        sync_model_properties(self._compiled, int(flags))

    def step(self, state_in, state_out, control, contacts, dt):
        model, data = self.model, self.rigid_data
        with wp.ScopedDevice(model.device), self._scoped_deterministic_config():
            self._enable_rne_postconstraint(state_out)
            self._apply_rigid_control(model, state_in, control, data)
            if (
                self.update_data_interval > 0
                and self._step % self.update_data_interval == 0
            ):
                self._update_rigid_data(data, model, state_in)
            self.rigid_model.opt.timestep.fill_(dt)
            if not self.rigid_model.opt.run_collision_detection:
                self._pack_external_contacts(model, state_in, contacts)
            self._rigid_step(self.rigid_model, self.rigid_data)
            self._update_newton_state(model, state_out, data, state_prev=state_in)
        self._step += 1
        return None

    def _update_rigid_data(self, rigid_data, model, state=None):
        bridge.update_rigid_coordinates(self, model, state, rigid_data)

    def _update_newton_state(self, model, state, rigid_data, state_prev):
        rigid_state = getattr(state, "rigid", None)
        if (
            state.body_qdd is not None
            or state.body_parent_f is not None
            or getattr(rigid_state, "qfrc_actuator", None) is not None
        ):
            raise UnsupportedModelError(
                "body_qdd, body_parent_f (joint reactions) and qfrc_actuator outputs"
            )
        bridge.update_newton_state(
            self, self._local_fk(), model, state, rigid_data, state_prev
        )

    def _apply_rigid_control(self, model, state, control, rigid_data):
        bridge.apply_control(self, model, state, control, rigid_data)

    def _create_inverse_shape_mapping(self):
        bridge.create_inverse_shape_mapping(self)

    def _pack_external_contacts(self, model, state_in, contacts):
        bridge.pack_contacts(self, model, state_in, contacts)

    def update_contacts(self, contacts, state=None):
        bridge.export_contacts(self, contacts)
