"""Plane/cylinder contacts obey separation and rigid-transform invariants."""

from contextlib import closing
from math import cos, radians, sin

import newton
import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from simphysica.runtime import PhysicsConfig, RigidSimulation, RigidSimulationConfig


@pytest.mark.parametrize(
    ("device", "captured"),
    [
        ("cpu", False),
        pytest.param("cuda:0", False, marks=pytest.mark.gpu),
        pytest.param("cuda:0", True, marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("world_angles_deg", [(0, 0, 0), (0, 90, 0), (30, 20, 10)])
@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
def test_plane_cylinder_separation_is_rotation_invariant(
    device, captured, world_angles_deg, scale
):
    builder = newton.ModelBuilder(gravity=0)
    cfg = newton.ModelBuilder.ShapeConfig(density=0, margin=0, gap=0)
    frame = Rotation.from_euler("xyz", world_angles_deg, degrees=True)
    normal = frame.apply([0, 0, 1])
    floor = builder.add_shape_plane(plane=(*normal, 0), cfg=cfg)
    radius, half_height, mass = 0.05 * scale, 0.0018 * scale, 0.1
    inertia = np.diag(
        [mass * (3 * radius**2 + 4 * half_height**2) / 12] * 2 + [mass * radius**2 / 2]
    )
    separated, penetrating, contact_shapes = [], [], set()
    for yaw_deg in [-157.5, -142.5, -67.5, -22.5, 22.5, 67.5, 142.5, 157.5]:
        for tilt in [0.8e-6, 1e-6, 1.2e-6]:
            for flipped in [False, True]:
                yaw = radians(yaw_deg)
                local = Rotation.from_quat(
                    [
                        cos(yaw / 2) * sin(tilt / 2),
                        sin(yaw / 2) * sin(tilt / 2),
                        sin(yaw / 2) * cos(tilt / 2),
                        cos(yaw / 2) * cos(tilt / 2),
                    ]
                )
                if flipped:
                    local = local * Rotation.from_euler("x", 180, degrees=True)
                quaternion = (frame * local).as_quat().astype(np.float32)
                for gap in [0.0044 * scale, -0.0001 * scale]:
                    point = [
                        0.15 * scale * (len(separated) + len(penetrating)),
                        0,
                        half_height + gap,
                    ]
                    position = frame.apply(point).astype(np.float32)
                    body = builder.add_body(
                        xform=wp.transform(position, quaternion),
                        mass=mass,
                        inertia=inertia,
                        lock_inertia=True,
                    )
                    shape = builder.add_shape_cylinder(
                        body, radius=radius, half_height=half_height, cfg=cfg
                    )
                    if gap > 0:
                        separated.append(body)
                    else:
                        penetrating.append(body)
                        contact_shapes.add(shape)
    # Rotation preserves the analytic gap; tilt changes it by at most r*tilt.
    assert 0.0044 * scale - radius * 1.2e-6 > 0.004 * scale
    with closing(
        RigidSimulation(
            builder.finalize(device=device),
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    rigid_native_contacts=True,
                    use_cuda_graph=captured,
                    contact_forces=True,
                    dt=0.001,
                    rigid_contact_max=512,
                    nconmax=512,
                )
            ),
        )
    ) as simulation:
        initial = simulation.get_body_state(separated)
        simulation.step(1)
        contacts = simulation.get_contacts()
        assert contacts.count > 0
        for first, second in zip(contacts.shape0, contacts.shape1):
            assert floor in (first, second)
            cylinder = int(second if first == floor else first)
            assert cylinder in contact_shapes, "A separated cylinder touched the plane"
        state = simulation.get_body_state(separated)
        # Force-free bodies stay still to float32 roundoff at each length scale.
        np.testing.assert_allclose(
            state.position, initial.position, rtol=0, atol=2e-7 * scale
        )
        np.testing.assert_allclose(state.linear_velocity, 0, rtol=0, atol=1e-6 * scale)
        lifted = simulation.get_body_state(penetrating)
        assert np.all(lifted.linear_velocity[0] @ normal > 0)
