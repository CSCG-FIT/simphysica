"""Explicit pair laws survive model construction and native contact mixing."""

from contextlib import closing

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import (
    PhysicsConfig,
    RigidSimulation,
    RigidSimulationConfig,
    add_contact_pairs,
)


def _builder_and_pair():
    builder = newton.ModelBuilder()
    floor = builder.add_ground_plane(
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.2, margin=0, gap=0)
    )
    body = builder.add_body(
        xform=wp.transform([0, 0, 0.0498], wp.quat_identity()), label="sphere"
    )
    sphere = builder.add_shape_sphere(
        body,
        radius=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.1, margin=0, gap=0),
    )
    return builder, {
        "shape0": floor,
        "shape1": sphere,
        "condim": 6,
        "friction": [0.6, 0.7, 0.006, 0.004, 0.005],
        "solref": [0.004, 1],
        "solreffriction": [0, 0],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2],
        "margin": 0,
        "gap": 0.00001,
    }


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_explicit_pair_controls_native_cpu_and_gpu_contact_law(device):
    builder, pair = _builder_and_pair()
    assert add_contact_pairs(builder, [pair], world=0) == (0,)
    model = builder.finalize(device=device)
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    rigid_native_contacts=True,
                    use_cuda_graph=device != "cpu",
                    contact_forces=True,
                    dt=0.001,
                    rigid_contact_max=128,
                    nconmax=128,
                )
            ),
        )
    ) as simulation:
        backend = simulation.backend_solver
        m = backend.rigid_model
        assert m.npair == 1
        assert int(m.pair_dim.numpy()[0]) == 6
        for name in ("friction", "solref", "solreffriction", "solimp", "margin", "gap"):
            np.testing.assert_allclose(
                getattr(m, f"pair_{name}").numpy()[0, 0],
                pair[name],
                rtol=1e-6,
                atol=1e-7,
            )
        simulation.step(1)
        data = backend.rigid_data
        count = int(data.nacon.numpy()[0])
        assert count > 0
        dimensions = data.contact.dim.numpy()[:count]
        friction = data.contact.friction.numpy()[:count]
        solref = data.contact.solref.numpy()[:count]
        solimp = data.contact.solimp.numpy()[:count]
        assert set(dimensions) == {6}
        for values, expected in (
            (friction, pair["friction"]),
            (solref, pair["solref"]),
            (solimp, pair["solimp"]),
        ):
            for value in values:
                np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "changed",
    [
        {"shape0": True},
        {"friction": [0.6, 0.6, 0.006]},
        {"solreffriction": [np.nan, 0]},
    ],
)
def test_invalid_pair_batch_does_not_partially_author_a_model(changed):
    builder, valid = _builder_and_pair()
    invalid = {**valid, **changed}
    with pytest.raises(ValueError):
        add_contact_pairs(builder, [valid, invalid])
    model = builder.finalize(device="cpu")
    assert model.custom_frequency_counts.get("rigid:pair", 0) == 0


def test_existing_unordered_pair_cannot_be_replaced():
    builder, pair = _builder_and_pair()
    add_contact_pairs(builder, [pair])
    with pytest.raises(ValueError, match="already exists"):
        add_contact_pairs(
            builder, [{**pair, "shape0": pair["shape1"], "shape1": pair["shape0"]}]
        )
    model = builder.finalize(device="cpu")
    assert model.custom_frequency_counts["rigid:pair"] == 1
    np.testing.assert_allclose(model.rigid.pair_friction.numpy()[0], pair["friction"])
