"""The local collision driver and SimulationWorld refuse configurations they lack."""

import newton
import numpy as np
import pytest
import warp as wp

from simphysica.runtime import PhysicsConfig
from simphysica.runtime.simulation_world import SimulationWorld
from simphysica.solvers.collision_pipeline import CollisionPipeline


def _model(*, shape="box", particles=False, scale=1.0, heightfield=False):
    builder = newton.ModelBuilder(gravity=0.0)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    if shape == "sphere":
        builder.add_shape_sphere(-1, radius=0.1)
    elif shape == "mesh":
        box = newton.Mesh.create_box(0.1, 0.1, 0.1, duplicate_vertices=False)
        builder.add_shape_mesh(-1, mesh=box, scale=(scale, scale, scale))
    if heightfield:
        field = newton.Heightfield(np.zeros((3, 3), np.float32), nrow=3, ncol=3)
        builder.add_shape_heightfield(heightfield=field)
    if particles:
        builder.add_particle(pos=(0.0, 0.0, 0.2), vel=(0.0, 0.0, 0.0), mass=0.01)
    return builder.finalize(device="cpu")


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: CollisionPipeline(_model(), broad_phase="explicit"), "broad_phase"),
        (lambda: CollisionPipeline(_model(), broad_phase="nxn"), "broad_phase"),
        (lambda: CollisionPipeline(_model(), reduce_contacts=False), "reduce_contacts"),
        (lambda: CollisionPipeline(_model(), deterministic=True), "deterministic"),
        (lambda: CollisionPipeline(_model(), contact_matching="latest"), "matching"),
        (lambda: CollisionPipeline(_model(), requires_grad=True), "requires_grad"),
        (lambda: CollisionPipeline(_model(heightfield=True)), "heightfield"),
        (
            lambda: CollisionPipeline(
                _model(particles=True), enable_rigid_soft_full_surface_contact=True
            ),
            "full_surface",
        ),
        (
            lambda: CollisionPipeline(_model(shape="sphere", particles=True)),
            "SPHERE",
        ),
        (
            lambda: CollisionPipeline(_model(shape="mesh", particles=True, scale=2.0)),
            "mesh scale",
        ),
        (
            lambda: SimulationWorld(_model(), PhysicsConfig(broad_phase="explicit")),
            "broad_phase",
        ),
        (
            lambda: SimulationWorld(
                _model(), PhysicsConfig(solver="rigid", reduce_contacts=False)
            ),
            "reduce_contacts",
        ),
        (lambda: SimulationWorld(_model(), PhysicsConfig(solver="vbd")), "vbd"),
        (
            lambda: SimulationWorld(
                _model(particles=True), PhysicsConfig(solver="xpbd")
            ),
            "xpbd",
        ),
    ],
)
def test_unimplemented_configurations_fail_at_construction(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def _production_like(device, meshes):
    """Two worlds of (SDF on CUDA) meshes, a hull, boxes and particles, plus globals."""
    rng = np.random.default_rng(3)
    builder = newton.ModelBuilder(gravity=0.0)
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.002, margin=0.0)
    visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.02, cfg=cfg)  # shared table
    builder.add_particle((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), 0.01)  # global
    for w in range(2):
        builder.begin_world()
        box = newton.Mesh.create_box(0.05, 0.04, 0.03, duplicate_vertices=False)
        if wp.get_device(device).is_cuda:  # texture SDFs need CUDA
            box.build_sdf(
                max_resolution=32, narrow_band_range=(-0.01, 0.01), margin=0.005
            )
        hull = newton.Mesh.create_box(0.03, 0.02, 0.01, duplicate_vertices=False)
        for k in range(2 + w):
            body = builder.add_body(
                xform=wp.transform((0.2 * k, 0.0, 0.2), wp.quat_identity())
            )
            if meshes:
                mesh = builder.add_shape_mesh(body, mesh=box, cfg=cfg)
            else:
                mesh = builder.add_shape_box(body, hx=0.05, hy=0.04, hz=0.03, cfg=cfg)
            builder.add_shape_box(body, hx=0.01, hy=0.01, hz=0.01, cfg=visual)
        body = builder.add_body()
        builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
        builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
        builder.add_shape_collision_filter_pair(mesh, mesh + 2)
        for p in rng.uniform(-0.1, 0.1, (5 + w, 3)):
            builder.add_particle(tuple(p), (0.0, 0.0, 0.0), 0.01, radius=0.005)
        builder.end_world()
    return builder.finalize(device=device)


def _same(a, b, path):
    if a is None or b is None:
        assert a is None and b is None, path
    elif isinstance(a, wp.array):
        assert (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device), path
        np.testing.assert_array_equal(a.numpy(), b.numpy(), err_msg=path)
    else:
        assert a == b, path


@pytest.mark.parametrize("meshes", [True, False])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_constructor_buffers_match_newton_pipeline(device, meshes):
    """Locally built capacities, pair tables and buffers equal the ones
    Newton 1.4's CollisionPipeline constructor allocates (and the kernels
    read), for the default estimate and explicit capacities."""
    model = _production_like(device, meshes)
    kinds = model.shape_type.numpy()
    assert (int(newton.GeoType.MESH) in kinds) == meshes
    assert int(newton.GeoType.CONVEX_MESH) in kinds
    assert (model.particle_world.numpy() < 0).any()
    for options in ({}, dict(rigid_contact_max=777, max_triangle_pairs=5000,
                             contact_reduction_hashtable_size_factor=0.5)):  # fmt: skip
        model.rigid_contact_max = 0
        local = CollisionPipeline(model, **options)
        local_max, model.rigid_contact_max = model.rigid_contact_max, 0
        ref = newton.CollisionPipeline(model, broad_phase="sap", **options)
        assert local_max == model.rigid_contact_max == ref.rigid_contact_max
        for name in ("rigid_contact_max", "soft_contact_max", "shape_pairs_max"):
            assert getattr(local, name) == getattr(ref, name), name
        assert local.soft_rigid_contact_pair_count == ref.soft_rigid_contact_pair_count
        _same(
            local.soft_rigid_contact_pairs, ref.soft_rigid_contact_pairs, "soft pairs"
        )
        _same(local.shape_pairs_excluded, ref.shape_pairs_excluded, "excluded")
        assert local.shape_pairs_excluded_count == ref.shape_pairs_excluded_count >= 2
        for name in ("broad_phase_pair_count", "broad_phase_shape_pairs", "geom_data",
                     "geom_transform"):  # fmt: skip
            _same(getattr(local, name), getattr(ref, name), name)
        sap = ("world_index_map", "world_slice_ends", "world_count", "num_regular_worlds",
               "max_shapes_per_world", "sap_projection_lower", "sap_projection_upper",
               "sap_sort_index", "sap_range", "sap_cumulative_sum", "segment_indices",
               "sort_type", "sweep_thread_count_multiplier")  # fmt: skip
        for name in sap:
            _same(
                getattr(local.broad_phase, name), getattr(ref.broad_phase, name), name
            )
        ours, theirs = local.narrow_phase, ref.narrow_phase
        assert ours.has_meshes == theirs.has_meshes == meshes
        # Every buffer the local kernels read; the counter array drops
        # Newton's SDF-SDF slot (hydroelastic pairs are rejected).
        narrow = [
            n
            for n, v in vars(theirs).items()
            if isinstance(v, (wp.array, int, bool)) and hasattr(ours, n)
        ]
        narrow += ["shape_pairs_mesh", "triangle_pairs", "mesh_mesh_block_offsets"]
        required = {"gjk_candidate_pairs_count", "triangle_pairs", "total_num_threads"}
        assert required <= set(narrow)
        for name in set(narrow) - {"_counter_array"}:
            _same(getattr(ours, name), getattr(theirs, name), f"narrow.{name}")
        reducer, pinned = ours.global_contact_reducer, theirs.global_contact_reducer
        assert (reducer is not None) == (pinned is not None) == meshes
        for name in () if pinned is None else ("capacity", "values_per_key"):
            _same(getattr(reducer, name), getattr(pinned, name), name)
        for name in () if pinned is None else ("capacity", "keys", "active_slots"):
            _same(
                getattr(reducer.hashtable, name), getattr(pinned.hashtable, name), name
            )
        if meshes:
            data, pinned_data = reducer.data(), pinned.get_data_struct()
            for name in pinned_data._cls.vars:
                _same(getattr(data, name), getattr(pinned_data, name), name)
        contacts, control = local.contacts(), ref.contacts()
        fields = vars(control)
        assert set(vars(contacts)) == set(fields)
        for name, value in fields.items():
            if value is None or isinstance(value, (wp.array, int, float, str)):
                _same(getattr(contacts, name), value, f"contacts.{name}")
