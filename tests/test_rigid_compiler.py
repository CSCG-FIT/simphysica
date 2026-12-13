"""Verify local Newton -> RigidModel compiler matches RigidSolver and steps cleanly."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import add_contact_pairs, register_physics_attributes
from simphysica.solvers.rigid_solver import RigidSolver
from simphysica.solvers.rigid_types import EqType


def _build_scene():
    builder = newton.ModelBuilder()
    register_physics_attributes(builder)
    builder.add_ground_plane()

    # Articulated 2-DOF arm with position-velocity actuation + mimic joint.
    base = builder.add_link(
        mass=2.0,
        inertia=wp.mat33(np.diag([0.02, 0.02, 0.02])),
        label="arm/base",
    )
    j_base = builder.add_joint_fixed(
        parent=-1,
        child=base,
        parent_xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()),
        label="arm/base_fix",
    )
    builder.add_shape_box(base, hx=0.05, hy=0.05, hz=0.05)

    link1 = builder.add_link(
        mass=0.5,
        inertia=wp.mat33(np.diag([0.002, 0.003, 0.004])),
        label="arm/link1",
    )
    j1 = builder.add_joint_revolute(
        parent=base,
        child=link1,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()),
        child_xform=wp.transform((-0.1, 0.0, 0.0), wp.quat_identity()),
        limit_lower=-1.2,
        limit_upper=1.2,
        target_ke=80.0,
        target_kd=8.0,
        armature=0.02,
        damping=0.5,
        effort_limit=20.0,
        label="arm/j1",
    )
    builder.add_shape_capsule(link1, radius=0.025, half_height=0.08)

    finger1 = builder.add_link(
        mass=0.05,
        inertia=wp.mat33(np.diag([1e-4, 1e-4, 1e-4])),
        label="arm/f1",
    )
    jf1 = builder.add_joint_prismatic(
        parent=link1,
        child=finger1,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()),
        limit_lower=0.0,
        limit_upper=0.04,
        target_ke=500.0,
        target_kd=10.0,
        armature=0.01,
        damping=2.0,
        effort_limit=15.0,
        label="arm/jf1",
    )
    s_f1 = builder.add_shape_box(finger1, hx=0.015, hy=0.01, hz=0.02)

    finger2 = builder.add_link(
        mass=0.05,
        inertia=wp.mat33(np.diag([1e-4, 1e-4, 1e-4])),
        label="arm/f2",
    )
    jf2 = builder.add_joint_prismatic(
        parent=link1,
        child=finger2,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()),
        limit_lower=-0.04,
        limit_upper=0.0,
        armature=0.01,
        damping=2.0,
        effort_limit=15.0,
        label="arm/jf2",
    )
    builder.add_shape_box(finger2, hx=0.015, hy=0.01, hz=0.02)
    builder.add_constraint_mimic(jf2, jf1, coef0=0.0, coef1=-1.0)
    builder.add_articulation([j_base, j1, jf1, jf2])

    # Free rigid convex mesh box resting above the ground plane.
    verts = np.array(
        [
            [-0.04, -0.04, -0.04],
            [0.04, -0.04, -0.04],
            [0.04, 0.04, -0.04],
            [-0.04, 0.04, -0.04],
            [-0.04, -0.04, 0.04],
            [0.04, -0.04, 0.04],
            [0.04, 0.04, 0.04],
            [-0.04, 0.04, 0.04],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        dtype=np.int32,
    )
    mesh = newton.Mesh(verts, faces.ravel())
    cube = builder.add_body(
        xform=wp.transform((0.35, 0.0, 0.05), wp.quat_identity()),
        mass=0.2,
        inertia=wp.mat33(np.diag([2e-4, 2e-4, 2e-4])),
        label="cube",
    )
    s_cube = builder.add_shape_mesh(cube, mesh=mesh)

    # Explicit contact pair between finger1 and cube.
    add_contact_pairs(
        builder,
        [
            {
                "shape0": s_f1,
                "shape1": s_cube,
                "condim": 4,
                "friction": [0.8, 0.8, 0.01, 0.001, 0.001],
                "solref": [0.01, 1.0],
                "solreffriction": [0.02, 1.0],
                "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
                "margin": 0.0,
                "gap": 0.0,
            }
        ],
    )

    # Disabled weld equality (like P3 snap-fit).
    builder.add_custom_values(
        **{
            "rigid:equality_constraint_type": int(EqType.WELD),
            "rigid:equality_constraint_objtype": 1,
            "rigid:equality_constraint_body1": base,
            "rigid:equality_constraint_body2": cube,
            "rigid:equality_constraint_anchor": wp.vec3(),
            "rigid:equality_constraint_torquescale": 1.0,
            "rigid:equality_constraint_relpose": wp.transform_identity(),
            "rigid:equality_constraint_joint1": -1,
            "rigid:equality_constraint_joint2": -1,
            "rigid:equality_constraint_polycoef": [0.0] * 5,
            "rigid:equality_constraint_label": "snap",
            "rigid:equality_constraint_enabled": False,
            "rigid:equality_constraint_world": 0,
            "rigid:eq_solref": wp.vec2(0.005, 1.0),
            "rigid:eq_solimp": wp.types.vector(length=5, dtype=wp.float32)(
                0.9, 0.95, 0.001, 0.5, 2.0
            ),
        }
    )
    return builder


@pytest.mark.gpu
def test_rigid_compiler_compiles_and_steps_on_gpu():
    model = _build_scene().finalize(device="cuda:0")
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    solver = RigidSolver(
        model,
        use_native_contacts=True,
        enable_multiccd=True,
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        iterations=50,
        ls_iterations=25,
        impratio=100.0,
        nconmax=256,
        njmax=512,
    )
    rm, rd = solver.rigid_model, solver.rigid_data
    assert (rm.nbody, rm.njnt, rm.nv, rm.nq, rm.ngeom, rm.nu, rm.neq, rm.npair) == (
        6,
        4,
        9,
        10,
        6,
        2,
        2,
        1,
    )
    assert rm.nmesh == 1
    assert np.all(np.isfinite(rm.body_invweight0.numpy()))
    assert np.all(np.isfinite(rm.dof_invweight0.numpy()))
    assert np.all(np.isfinite(rm.actuator_acc0.numpy()))

    # Drive j1 and jf1 to 0.02 and step 20 GPU substeps.
    targets = np.zeros(model.joint_dof_count, dtype=np.float32)
    targets[:2] = 0.02
    control.joint_target_q.assign(targets)
    for _ in range(20):
        solver.step(state_0, state_1, control, None, 0.002)
        state_0, state_1 = state_1, state_0

    qpos = rd.qpos.numpy()[0]
    assert np.all(np.isfinite(qpos))
    assert qpos[0] > 0.005  # revolute j1 advances under actuator + gravity
    assert qpos[1] > 0.005  # prismatic jf1 advances toward target
    assert qpos[2] == pytest.approx(-qpos[1], abs=1e-3)  # mimic jf2 tracks -jf1
    assert 0.039 <= qpos[5] <= 0.049  # free convex cube drops toward ground plane

    # Verify notify_model_changed toggles weld equality cleanly without error.
    enabled = model.rigid.equality_constraint_enabled.numpy().copy()
    enabled[0] = True
    model.rigid.equality_constraint_enabled.assign(enabled)
    solver.notify_model_changed(int(newton.ModelFlags.CONSTRAINT_PROPERTIES))
    assert bool(rd.eq_active.numpy()[0, 0]) is True


@pytest.mark.gpu
def test_plane_contacts_do_not_depend_on_the_mesh_frame_origin():
    """A hull authored about its base face rests like one authored about its centre.

    Blocks are often authored with the origin on the face they stand on. The
    compiler stores every hull about the mean of its vertices, so each block
    still gets one plane contact per base corner.
    """
    half = np.array([0.03, 0.015, 0.015])
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32
    )
    faces = np.array(
        [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1]
        + [2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3],
        dtype=np.int32,
    )
    builder = newton.ModelBuilder()
    register_physics_attributes(builder)
    ground = builder.add_ground_plane()
    bodies, shapes, base_offsets = [], [], (-half[2], 0.0)
    for index, base in enumerate(base_offsets):
        verts = corners * half
        # The base face sits at z = base in the body frame.
        verts[:, 2] += half[2] + base
        body = builder.add_body(
            xform=wp.transform(
                (0.2 * index, 0.0, 2e-4 - float(base)), wp.quat_identity()
            )
        )
        bodies.append(body)
        shapes.append(
            builder.add_shape_convex_hull(body, mesh=newton.Mesh(verts, faces))
        )
    model = builder.finalize(device="cuda:0")
    state_0, state_1, control = model.state(), model.state(), model.control()
    solver = RigidSolver(
        model,
        use_native_contacts=True,
        enable_multiccd=True,
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        iterations=50,
        ls_iterations=25,
        impratio=100.0,
        nconmax=64,
        njmax=256,
    )
    for _ in range(150):
        solver.step(state_0, state_1, control, None, 0.002)
        state_0, state_1 = state_1, state_0

    data = solver.rigid_data
    contact_geoms = data.contact.geom.numpy()[: int(data.nacon.numpy()[0])]
    plane, *geoms = solver.shape_to_rigid_geom.numpy()[[ground, *shapes]]
    on_plane = (contact_geoms == plane).any(axis=1)
    assert [
        int((on_plane & (contact_geoms == geom).any(axis=1)).sum()) for geom in geoms
    ] == [4, 4]
    base_height = state_0.body_q.numpy()[bodies, 2] + np.array(base_offsets)
    assert base_height[1] == pytest.approx(base_height[0], abs=2e-5)
    np.testing.assert_allclose(
        solver.rigid_model.geom_pos.numpy()[0, geoms],
        [[0.0, 0.0, 0.0], [0.0, 0.0, half[2]]],
        atol=1e-6,
    )
