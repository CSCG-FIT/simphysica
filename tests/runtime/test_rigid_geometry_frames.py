"""An inertia update must not change the collision frame of a resting solid."""

from contextlib import closing

import newton
import numpy as np
import warp as wp

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


def test_cpu_wedge_keeps_its_flat_support_after_inertia_diagonalization():
    width, depth, height, mass = 0.09, 0.045, 0.0375, 0.04404375
    vertices = np.array(
        [
            [-width / 2, -depth / 2, -height / 2],
            [width / 2, -depth / 2, -height / 2],
            [-width / 2, -depth / 2, height / 2],
            [-width / 2, depth / 2, -height / 2],
            [width / 2, depth / 2, -height / 2],
            [-width / 2, depth / 2, height / 2],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [3, 5, 4],
            [0, 3, 4],
            [0, 4, 1],
            [0, 2, 5],
            [0, 5, 3],
            [1, 4, 5],
            [1, 5, 2],
        ]
    )
    # Exact centroidal inertia of a uniform right-triangular prism. Its XZ
    # product of inertia makes the principal frame differ from the body frame.
    inertia = mass * np.array(
        [
            [depth**2 / 12 + height**2 / 18, 0, width * height / 36],
            [0, (width**2 + height**2) / 18, 0],
            [width * height / 36, 0, width**2 / 18 + depth**2 / 12],
        ]
    )
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0, mu=0.8, ke=200000, kd=1000, gap=0.0001
    )
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(
        xform=wp.transform([0, 0, height / 2 + 0.0005], wp.quat_identity()),
        mass=mass,
        com=[-width / 6, 0, -height / 6],
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_convex_hull(
        body,
        mesh=newton.Mesh(vertices, faces.flatten(), compute_inertia=False),
        cfg=cfg,
    )
    with closing(
        RigidSimulation(
            builder.finalize(device="cpu"),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    rigid_native_contacts=True,
                    enable_multiccd=True,
                    dt=0.001,
                    iterations=30,
                )
            ),
        )
    ) as simulation:
        simulation.step(300)
        state = simulation.get_body_state([body])
        # The COM lies well inside the flat base. A 0.5 mm settling drop must
        # not produce centimetres of lateral travel or turn the wedge over.
        np.testing.assert_allclose(state.position[0, 0], [0, 0, height / 2], atol=0.001)
        assert abs(float(state.orientation[0, 0, 3])) > np.cos(np.deg2rad(0.5))
