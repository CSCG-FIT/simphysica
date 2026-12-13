"""Exclude Newton's artificial kinematic inertia from convergence scaling.

the rigid solver normalizes convergence with the current inertia trace.
Newton holds kinematic DOFs with a large artificial armature. Counting that
armature makes even unconverged contacts stop after one iteration. Normalize
by the movable DOFs instead; the inertia used to solve or integrate is intact.
The constraint solve and no-slip postsolve call these scales explicitly.
"""

import newton
import warp as wp

from .rigid_types import MINVAL


@wp.kernel
def _movable_inertia_scale(
    rownnz: wp.array[int],
    rowadr: wp.array[int],
    inertia: wp.array2d[float],
    dof_map: wp.array2d[int],
    dof_body: wp.array[int],
    flags: wp.array[int],
    scale: wp.array[float],
):
    world = wp.tid()
    trace = float(0.0)
    for i in range(dof_map.shape[1]):
        dof = dof_map[world, i]
        body = int(-1)
        if dof >= 0:
            body = dof_body[dof]
        if body < 0 or not (flags[body] & int(newton.BodyFlags.KINEMATIC)):
            trace += inertia[world, rowadr[i] + rownnz[i] - 1]
    scale[world] = 1.0 / wp.max(1e-15, trace)


@wp.kernel
def _noslip_tolerance(
    tolerance: wp.array[float],
    full_scale: wp.array[float],
    movable_scale: wp.array[float],
    output: wp.array[float],
):
    world = wp.tid()
    # improvement / movable_trace < configured_tolerance, expressed in the
    # native no-slip kernel's improvement / full_trace coordinates.
    output[world] = (
        tolerance[world % tolerance.shape[0]] * full_scale[world] / movable_scale[world]
    )


@wp.kernel(enable_backward=False)
def _trace_scale(
    nv: int,
    width: wp.array[int],
    start: wp.array[int],
    mass: wp.array2d[float],
    out: wp.array[float],
):
    world = wp.tid()
    trace = float(0.0)
    for i in range(nv):
        trace += mass[world, start[i] + width[i] - 1]
    out[world] = 1.0 / wp.max(MINVAL, trace)


def full_inertia_scale(model, data, output):
    """Write one inverse inertia trace per world, using each CSR row's diagonal."""
    wp.launch(
        _trace_scale,
        data.nworld,
        inputs=[model.nv, model.M_rownnz, model.M_rowadr, data.M],
        outputs=[output],
        device=data.M.device,
    )


def movable_inertia_scale(model, data, output, kinematic):
    """Inverse trace over DOFs of non-kinematic bodies.

    ``kinematic`` is Newton's (rigid DOF -> Newton DOF map, Newton DOF ->
    body map, body flags); the flags are read live on the device.
    """
    mapping, bodies, flags = kinematic
    wp.launch(
        _movable_inertia_scale,
        data.nworld,
        inputs=[model.M_rownnz, model.M_rowadr, data.M, mapping, bodies, flags],
        outputs=[output],
        device=data.M.device,
    )


def movable_noslip_tolerance(model, data, full, movable, output):
    """Per-world no-slip tolerance in full-trace units for a movable-trace target."""
    wp.launch(
        _noslip_tolerance,
        data.nworld,
        inputs=[model.opt.noslip_tolerance, full, movable],
        outputs=[output],
        device=data.M.device,
    )
