"""Stable view of the active Newton state buffer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .types import StateSnapshot

if TYPE_CHECKING:
    from .rigid import RigidSimulation


class SimulationState:
    """Resolve every property through the runtime's current state buffer."""

    def __init__(self, simulation: RigidSimulation) -> None:
        self._simulation = simulation

    @property
    def body_q(self):
        return self._simulation._world.state.body_q

    @property
    def body_qd(self):
        return self._simulation._world.state.body_qd

    @property
    def joint_q(self):
        return self._simulation._world.state.joint_q

    @property
    def joint_qd(self):
        return self._simulation._world.state.joint_qd

    @property
    def particle_q(self):
        return self._simulation._world.state.particle_q

    @property
    def particle_qd(self):
        return self._simulation._world.state.particle_qd

    @property
    def particle_f(self):
        return self._simulation._world.state.particle_f

    @property
    def body_f(self):
        return self._simulation._world.state.body_f

    @property
    def time(self) -> float:
        return self._simulation.time

    @property
    def frame(self) -> int:
        return self._simulation.frame

    def snapshot(self, env_ids=None, device: str = "cpu") -> StateSnapshot:
        return self._simulation._snapshot(env_ids=env_ids, device=device)
