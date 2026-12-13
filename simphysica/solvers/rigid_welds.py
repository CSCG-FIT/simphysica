"""Read rigid weld-equality reaction forces for Newton equality rows.

rigid appends six constraint rows per active weld: three linear rows whose
force is the world-frame vector acting on body 1 (the reaction on body 2 is its
negative), and three angular rows equal to twice the constraint torque on
body 1, expressed in body 2's frame. Both statements hold for a satisfied
weld; the angular factor comes from rigid quaternion-error Jacobian.
"""

from __future__ import annotations

import numpy as np

_EQUALITY_CONSTRAINT = 0  # mjtConstraint.mjCNSTR_EQUALITY


class RigidWeldForces:
    """Backend adapter for one world of a Newton ``RigidSolver``."""

    def __init__(self, solver, newton_equality_ids) -> None:
        self._solver = solver
        mapping = np.asarray(solver.rigid_eq_to_model_eq.numpy())
        if mapping.ndim != 2:
            raise ValueError("unexpected rigid equality mapping shape")
        rigid_for_model = {
            int(model_id): rigid_id
            for rigid_id, model_id in enumerate(mapping[0])
            if model_id >= 0
        }
        self._newton_ids = tuple(int(i) for i in newton_equality_ids)
        missing = [i for i in self._newton_ids if i not in rigid_for_model]
        if missing:
            raise ValueError(
                f"equality rows {missing} were not exported to rigid solver"
            )
        self._rigid_ids = np.array([rigid_for_model[i] for i in self._newton_ids])

    def read(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Return ``{newton_row: (force_on_body2_world, torque_on_body2_local2)}``.

        Only active welds appear. The torque is expressed in body 2's frame
        and acts about body 2's weld anchor. This synchronizes the device and
        copies the constraint arrays to the host.
        """

        data = self._solver.rigid_data
        count = int(data.nefc.numpy()[0])
        kind = data.efc.type.numpy()[0, :count]
        ids = data.efc.id.numpy()[0, :count]
        force = data.efc.force.numpy()[0, :count]
        first_row: dict[int, int] = {}
        for row in np.flatnonzero(kind == _EQUALITY_CONSTRAINT):
            first_row.setdefault(int(ids[row]), int(row))
        result = {}
        for newton_id, rigid_id in zip(self._newton_ids, self._rigid_ids):
            row = first_row.get(int(rigid_id))
            if row is None or row + 6 > count:
                continue
            rows = np.asarray(force[row : row + 6], dtype=np.float64)
            result[newton_id] = (-rows[:3], -0.5 * rows[3:])
        return result
