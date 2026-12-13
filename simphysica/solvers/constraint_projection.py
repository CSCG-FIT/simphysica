# SPDX-License-Identifier: Apache-2.0
"""Project constraint-space forces to generalized coordinates (the rigid solver).

The forward solver owns lambda and its state transitions. This module consumes
those live EFC rows; it does not change them, allocate scratch, or read back
world counts. Compact, sleeping and deterministic solves are rejected by
rigid_step.
"""

import warp as wp

from .constraint_rows import update_constraint_rows


@wp.kernel(enable_backward=False)
def _dense(
    count: wp.array[int],
    changed: wp.array[int],
    done: wp.array[bool],
    jac: wp.array3d[float],
    force: wp.array2d[float],
    capacity: int,
    nv: int,
    out: wp.array2d[float],
):
    w, dof = wp.tid()
    if count[w] == 0:
        out[w, dof] = 0.0
    elif dof < nv and not done[w] and changed[w] != 0:
        total = float(0.0)
        for row in range(wp.min(count[w], capacity)):
            total += jac[w, row, dof] * force[w, row]
        out[w, dof] = total


@wp.kernel(enable_backward=False)
def _reset_csr(
    count: wp.array[int],
    changed: wp.array[int],
    done: wp.array[bool],
    nv: int,
    out: wp.array2d[float],
):
    w, dof = wp.tid()
    if count[w] == 0 or (dof < nv and not done[w] and changed[w] != 0):
        out[w, dof] = 0.0


@wp.kernel(enable_backward=False)
def _scatter_csr(
    count: wp.array[int],
    changed: wp.array[int],
    done: wp.array[bool],
    starts: wp.array2d[int],
    widths: wp.array2d[int],
    cols: wp.array3d[int],
    jac: wp.array3d[float],
    force: wp.array2d[float],
    out: wp.array2d[float],
):
    w, row = wp.tid()
    if row < count[w] and not done[w] and changed[w] != 0:
        multiplier = force[w, row]
        if multiplier != 0.0:
            start = starts[w, row]
            for offset in range(widths[w, row]):
                k = start + offset
                wp.atomic_add(out, w, cols[w, 0, k], jac[w, 0, k] * multiplier)


def project_constraint_force(model, data, context, stable_fast=False):
    """Apply J.T @ lambda to rebuilding worlds; empty worlds always become zero."""
    efc = data.efc
    out = data.qfrc_constraint
    changed = context.state_changed_count if stable_fast else data.nefc
    masks = [data.nefc, changed, context.done]
    if model.is_sparse:
        wp.launch(
            _reset_csr,
            out.shape,
            inputs=[*masks, model.nv],
            outputs=[out],
            device=out.device,
        )
        wp.launch(
            _scatter_csr,
            (data.nworld, data.njmax),
            inputs=[*masks, efc.J_rowadr, efc.J_rownnz, efc.J_colind, efc.J, efc.force],
            outputs=[out],
            device=out.device,
        )
    else:
        wp.launch(
            _dense,
            out.shape,
            inputs=[*masks, efc.J, efc.force, data.njmax, model.nv],
            outputs=[out],
            device=out.device,
        )


def update_constraint(model, data, context, track_changes=False, stable_fast=False):
    """Update row forces/states, then project the new forces exactly once."""
    update_constraint_rows(model, data, context, track_changes)
    project_constraint_force(model, data, context, stable_fast)
