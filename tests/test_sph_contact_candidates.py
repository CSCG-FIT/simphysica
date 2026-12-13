"""Pruning disabled soft candidates preserves shape IDs and later activation."""

import copy

import newton
import numpy as np
import warp as wp

from simphysica.solvers.collision_pipeline import CollisionPipeline
from simphysica.solvers.rigid_sph import RigidSPHSolver


def test_particle_candidates_follow_collision_flags_without_remapping_ids():
    builder = newton.ModelBuilder()
    first = builder.add_shape_box(
        -1, xform=wp.transform([0, 0, 0], wp.quat_identity()), hx=0.1, hy=0.1, hz=0.1
    )
    second = builder.add_shape_box(
        -1,
        xform=wp.transform([0.5, 0, 0], wp.quat_identity()),
        hx=0.1,
        hy=0.1,
        hz=0.1,
    )
    builder.shape_flags[second] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
    for x in (0, 0.5):
        builder.add_particle(
            pos=wp.vec3(x, 0, 0.105), vel=wp.vec3(), mass=0.001, radius=0.01
        )
    model = builder.finalize(device="cpu")
    state = model.state()
    view = copy.copy(model)
    view.shape_flags = wp.clone(model.shape_flags)
    # Exercise only the contact boundary; no rigid/fluid stepping is necessary
    # to determine which exact geometric contacts must exist.
    adapter = RigidSPHSolver.__new__(RigidSPHSolver)
    adapter.model = model
    adapter.pipeline = CollisionPipeline(view, soft_contact_max=8, rigid_contact_max=1)
    adapter._fluid_pairs = adapter.pipeline.soft_rigid_contact_pairs.numpy()
    adapter._fluid_shape_flags = None
    adapter._refresh_fluid_pairs()
    adapter.fluid_contacts = adapter.pipeline.contacts()

    def contacted_shapes():
        adapter.pipeline.collide(state, adapter.fluid_contacts)
        n = int(adapter.fluid_contacts.soft_contact_count.numpy()[0])
        return set(adapter.fluid_contacts.soft_contact_shape.numpy()[:n])

    assert contacted_shapes() == {first}
    flags = model.shape_flags.numpy()
    flags[second] |= int(newton.ShapeFlags.COLLIDE_PARTICLES)
    model.shape_flags.assign(flags)
    adapter._refresh_fluid_pairs()
    assert contacted_shapes() == {first, second}
    # The original rigid flags remain available to the rigid solver.
    np.testing.assert_array_equal(model.shape_flags.numpy(), flags)
