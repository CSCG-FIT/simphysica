# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local collision driver over Newton's collision containers.

Construction (``collision_buffers``) resolves the local capacities,
the SAP world map, the sorted exclusion list and the particle/shape candidate
pairs on the host and allocates the broad-phase, narrow-phase, mesh reducer
and hashtable buffers and the ``Contacts`` container directly; Newton's
``CollisionPipeline``, ``NarrowPhase``, ``BroadPhaseSAP`` and kernel factories
are never instantiated. Each :meth:`CollisionPipeline.collide` call launches,
in the local order and with its arguments:

1. ``collision_aabb.compute_shape_aabbs``: world AABBs, narrow-phase shape data,
   contact counters zeroed and the contact generation bumped;
2. ``collision_sap.launch_sap``: segmented SAP candidates;
3. the ``collision_narrow`` primitive kernel and its GJK/MPR kernel (per thread,
   or per warp with ``cooperative_convex`` supports), the ``collision_mesh``
   stage, then the buffer check;
4. ``particle_shape_contacts`` soft contacts (optionally AABB-pruned).

Contact semantics are Newton's: counters count every contact and rows past
the capacity are dropped; candidate overflow is reported by the check. All
launches have fixed shapes, so the sequence can be captured in a CUDA graph.
Configurations without a local implementation raise at construction.
"""

from __future__ import annotations

import functools

import newton
import numpy as np
import warp as wp
from newton import GeoType
from newton._src.geometry.sdf_texture import TextureSDFData

from .collision_aabb import compute_shape_aabbs
from .collision_buffers import (
    NarrowBuffers,
    SapBuffers,
    collide_mask,
    estimate_rigid_contact_max,
    has_hydroelastic_pairs,
    shape_pairs_max,
)
from .collision_contact_data import ContactWriterData
from .collision_core import post_process_minkowski_only
from .collision_mesh import launch_mesh_stage
from .collision_narrow import (
    create_narrow_phase_kernel_gjk_mpr,
    create_narrow_phase_primitive_kernel,
    launch_verify,
    write_contact,
)
from .collision_sap import launch_sap
from .collision_support import support_map_lean
from .cooperative_convex import (
    cooperative_eligible,
    cooperative_support,
    cooperative_support_lean,
    write_contact_lane0,
)
from .particle_shape_contacts import (
    candidate_pairs,
    create_soft_contacts,
    create_soft_contacts_pruned,
    prune_soft_pairs,
    unsupported_reason,
)

# Shape types that need the full support map and axial rolling post-process.
_FULL_SUPPORT_TYPES = {
    int(GeoType.CAPSULE),
    int(GeoType.ELLIPSOID),
    int(GeoType.CYLINDER),
    int(GeoType.CONE),
}


@wp.kernel(enable_backward=False)
def _clear_counters(
    counters: wp.array[wp.int32],
    generation: wp.array[wp.int32],
    num_counters: int,
):
    """Zero every contact counter and bump the generation (wraps to 0)."""
    tid = wp.tid()
    if tid < num_counters:
        counters[tid] = 0
    if tid == 0:
        g = generation[0]
        if g == 2147483647:
            g = 0
        else:
            g = g + 1
        generation[0] = g


def clear_contacts(contacts) -> None:
    """the local ``Contacts.clear()``: counts reset, generation bumped.

    Stale rows are not cleared; consumers read only up to the counts.
    """
    if contacts.clear_buffers:
        raise ValueError("Contacts(clear_buffers=True) is not implemented locally")
    counters = contacts.contact_counters
    wp.launch(
        _clear_counters,
        dim=max(counters.shape[0], 1),
        inputs=[counters, contacts.contact_generation, counters.shape[0]],
        device=contacts.contact_generation.device,
        record_tape=False,
    )


@functools.cache
def _narrow_kernels(lean: bool, cooperative: bool):
    primitive = create_narrow_phase_primitive_kernel(write_contact)
    post = post_process_minkowski_only if lean else None
    if cooperative:
        convex = create_narrow_phase_kernel_gjk_mpr(
            write_contact_lane0,
            support_func=cooperative_support_lean if lean else cooperative_support,
            post_process_contact=post,
            lanes=32,
        )
    else:
        convex = create_narrow_phase_kernel_gjk_mpr(
            write_contact,
            support_func=support_map_lean if lean else None,
            post_process_contact=post,
        )
    return primitive, convex


def _unsupported(what: str) -> ValueError:
    return ValueError(
        f"CollisionPipeline: {what} is not implemented by the local driver"
    )


# the local ``CollisionPipeline`` options the driver accepts, with
# Newton's defaults except the broad phase (the local one is segmented SAP).
# Values without a local implementation raise in ``_options``.
_OPTIONS = dict(
    reduce_contacts=True,
    rigid_contact_max=None,
    max_triangle_pairs=1000000,
    shape_pairs_filtered=None,
    include_static_kinematic_pairs=True,
    soft_contact_max=None,
    soft_contact_margin=0.01,
    enable_rigid_soft_full_surface_contact=False,
    requires_grad=None,
    broad_phase="sap",
    narrow_phase=None,
    shape_pairs_max=None,
    deterministic=False,
    contact_matching="disabled",
    contact_report=False,
    verify_buffers=True,
    contact_reduction_hashtable_size_factor=0.25,
)


def _options(kwargs: dict) -> dict:
    unknown = set(kwargs) - set(_OPTIONS)
    if unknown:
        raise TypeError(f"CollisionPipeline: unexpected options {sorted(unknown)}")
    o = {**_OPTIONS, **kwargs}
    broad_phase = o["broad_phase"]
    if not isinstance(broad_phase, str) or broad_phase != "sap":
        raise _unsupported(
            f"broad_phase={broad_phase!r} (only the segmented 'sap' broad phase is)"
        )
    if o["narrow_phase"] is not None:
        raise _unsupported("a prebuilt NarrowPhase (custom contact writer)")
    if o["shape_pairs_filtered"] is not None:
        raise _unsupported("explicit shape pairs")
    if not o["reduce_contacts"]:
        raise _unsupported("reduce_contacts=False")
    if o["deterministic"]:
        raise _unsupported("deterministic contact sorting")
    if o["contact_matching"] != "disabled" or o["contact_report"]:
        raise _unsupported("contact matching/report")
    if o["enable_rigid_soft_full_surface_contact"]:
        raise _unsupported("enable_rigid_soft_full_surface_contact")
    if o["max_triangle_pairs"] <= 0:
        raise ValueError("max_triangle_pairs must be > 0")
    return o


def _has_meshes(model, colliding: np.ndarray, kinds: np.ndarray) -> bool:
    """Colliding meshes, or SDF shapes with edges (mesh-mesh SDF path)."""
    if np.any(colliding & (kinds == int(GeoType.MESH))):
        return True
    sdf, edges = model._shape_sdf_index, model.shape_edge_range
    if sdf is None or edges is None:
        return False
    return bool(np.any(colliding & (sdf.numpy() >= 0) & (edges.numpy()[:, 1] > 0)))


class CollisionPipeline:
    """The rigid and particle/shape collision driver over Newton containers.

    ``pipeline_kwargs`` are Newton ``CollisionPipeline`` options. The local
    options are ``prune_soft_contacts`` (AABB-reject particle/shape candidates
    before the soft narrow phase), ``block_dim`` and ``num_threads`` (launch
    geometry of the GJK/MPR, mesh and export kernels; Newton's defaults when
    None) and ``cooperative`` (one CUDA warp per convex pair when eligible).
    Launch geometry never changes work items, ordering or contact rules.

    Construction resolves capacities and pair tables on the host and
    allocates every buffer (``collision_buffers``) as the local
    constructor would; like it, it writes the resolved ``rigid_contact_max``
    back to ``model.rigid_contact_max``.
    """

    def __init__(
        self,
        model: newton.Model,
        *,
        prune_soft_contacts: bool = False,
        block_dim: int | None = None,
        num_threads: int | None = None,
        cooperative: bool = False,
        **pipeline_kwargs,
    ) -> None:
        o = _options(pipeline_kwargs)
        requires_grad = o["requires_grad"]
        if requires_grad is None:
            requires_grad = model.requires_grad
        if requires_grad:
            raise _unsupported("requires_grad (differentiable contacts)")
        if model.heightfield_count > 0:
            raise _unsupported("heightfield shapes")
        if model.shape_world is None:
            raise ValueError("model.shape_world is required for broad_phase=SAP")
        if has_hydroelastic_pairs(model):
            raise _unsupported("hydroelastic SDF contacts")

        device = model.device
        rigid_contact_max = o["rigid_contact_max"]
        if rigid_contact_max is None:
            rigid_contact_max = int(getattr(model, "rigid_contact_max", 0) or 0)
            if rigid_contact_max <= 0:
                rigid_contact_max = estimate_rigid_contact_max(model)
        # Newton keeps the model's default in sync with the resolved capacity.
        model.rigid_contact_max = rigid_contact_max

        count = int(model.shape_count)
        kinds = model.shape_type.numpy()
        colliding = collide_mask(model)
        self.model = model
        self.device = device
        self.requires_grad = False
        self.rigid_contact_max = rigid_contact_max
        self.soft_contact_margin = o["soft_contact_margin"]
        self.include_static_kinematic_pairs = o["include_static_kinematic_pairs"]
        self.shape_pairs_max = shape_pairs_max(model, o["shape_pairs_max"])
        excluded = model.shape_collision_filter_pairs_array()
        self.shape_pairs_excluded = (
            wp.array(excluded, dtype=wp.vec2i, device=device) if len(excluded) else None
        )
        self.shape_pairs_excluded_count = len(excluded)
        self.broad_phase = SapBuffers(model.shape_world.numpy(), colliding, device)
        self.broad_phase_pair_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.broad_phase_shape_pairs = wp.zeros(
            self.shape_pairs_max, dtype=wp.vec2i, device=device
        )
        self.geom_data = wp.zeros(count, dtype=wp.vec4, device=device)
        self.geom_transform = wp.zeros(count, dtype=wp.transform, device=device)
        narrow = NarrowBuffers(
            max_candidate_pairs=self.shape_pairs_max,
            max_triangle_pairs=o["max_triangle_pairs"],
            shape_aabb_lower=wp.zeros(count, dtype=wp.vec3, device=device),
            shape_aabb_upper=wp.zeros(count, dtype=wp.vec3, device=device),
            shape_voxel_resolution=model._shape_voxel_resolution,
            has_meshes=_has_meshes(model, colliding, kinds),
            verify_buffers=o["verify_buffers"],
            hashtable_size_factor=o["contact_reduction_hashtable_size_factor"],
            device=device,
        )
        self.narrow_phase = narrow
        self.block_dim = narrow.block_dim if block_dim is None else int(block_dim)
        self.num_threads = (
            narrow.total_num_threads if num_threads is None else int(num_threads)
        )

        lean = not (_FULL_SUPPORT_TYPES & set(kinds[colliding].tolist()))
        self.cooperative = bool(cooperative) and cooperative_eligible(
            model, self.device, self.block_dim, self.num_threads
        )
        self._primitive_kernel, self._convex_kernel = _narrow_kernels(
            lean, self.cooperative
        )
        self._mesh = bool(narrow.has_meshes)
        self._reducer_data = (
            narrow.global_contact_reducer.data() if self._mesh else None
        )
        self._verify = bool(narrow.verify_buffers)
        self._excluded = self.shape_pairs_excluded
        self._excluded_count = self.shape_pairs_excluded_count
        self._shape_count = count
        self._edge_range = (
            model.shape_edge_range
            if model.shape_edge_range is not None
            else narrow._empty_edge_range
        )
        self._edge_indices = (
            model.mesh_edge_indices
            if model.mesh_edge_indices is not None
            else narrow._empty_edge_indices
        )
        self._texture_sdf = (
            model._texture_sdf_data
            if model._texture_sdf_data is not None
            else wp.zeros(0, dtype=TextureSDFData, device=self.device)
        )

        pairs = candidate_pairs(model)
        # Every candidate keeps its replay slot even after set_soft_pairs.
        self._soft_tids_size = len(pairs)
        soft_contact_max = o["soft_contact_max"]
        self.soft_contact_max = (
            len(pairs) if soft_contact_max is None else soft_contact_max
        )
        if self.soft_contact_max and len(pairs):
            reason = unsupported_reason(model, pairs)
            if reason is not None:
                raise _unsupported(reason)
        self.prune_soft_contacts = bool(prune_soft_contacts)
        if self.prune_soft_contacts:
            capacity = min(len(pairs), max(16384, model.particle_count * 8))
            self._candidate_ids = wp.empty(capacity, dtype=int, device=self.device)
            self._candidate_count = wp.zeros(1, dtype=int, device=self.device)
        self.set_soft_pairs(pairs)

    @property
    def soft_rigid_contact_pairs(self) -> wp.array:
        """(particle, shape) candidates launched for soft contacts."""
        return self._soft_pairs

    @property
    def soft_rigid_contact_pair_count(self) -> int:
        return self._soft_pair_count

    def set_soft_pairs(self, pairs: np.ndarray) -> int:
        """Install a (subset of the) world-compatible candidate list.

        Replaces the device array, so a captured CUDA graph must be
        recaptured afterwards.
        """
        pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self._soft_pairs = wp.array(pairs, dtype=wp.vec2i, device=self.device)
        self._soft_pair_count = len(pairs)
        return self._soft_pair_count

    def contacts(self) -> newton.Contacts:
        """A Newton ``Contacts`` container sized for this driver."""
        model = self.model
        contacts = newton.Contacts(
            self.rigid_contact_max,
            self.soft_contact_max,
            soft_contact_tids_size=self._soft_tids_size,
            requires_grad=False,
            device=model.device,
            per_contact_shape_properties=False,
            requested_attributes=model.get_requested_contact_attributes(),
            contact_matching=False,
            contact_report=False,
        )
        model._add_custom_attributes(
            contacts, newton.Model.AttributeAssignment.CONTACT, requires_grad=False
        )
        return contacts

    def collide(self, state, contacts, *, soft_contact_margin=None) -> None:
        """Fill ``contacts`` for ``state``: rigid pairs, then particle/shape."""
        model, narrow = self.model, self.narrow_phase
        device = self.device
        margin = (
            self.soft_contact_margin
            if soft_contact_margin is None
            else soft_contact_margin
        )
        counters = contacts.contact_counters
        wp.launch(
            compute_shape_aabbs,
            dim=self._shape_count,
            inputs=[
                state.body_q,
                model.shape_transform,
                model.shape_body,
                model.shape_type,
                model.shape_scale,
                model.shape_collision_radius,
                model.shape_source_ptr,
                model.shape_margin,
                model.shape_gap,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                counters,
                contacts.contact_generation,
                self.broad_phase_pair_count,
                counters.shape[0],
            ],
            outputs=[
                narrow.shape_aabb_lower,
                narrow.shape_aabb_upper,
                self.geom_data,
                self.geom_transform,
            ],
            device=device,
            record_tape=False,
        )
        launch_sap(
            self.broad_phase,
            narrow.shape_aabb_lower,
            narrow.shape_aabb_upper,
            model.shape_collision_group,
            model.shape_world,
            self.broad_phase_shape_pairs,
            self.broad_phase_pair_count,
            shape_body=model.shape_body,
            body_flags=model.body_flags,
            include_static_kinematic_pairs=self.include_static_kinematic_pairs,
            filter_pairs=self._excluded,
            num_filter_pairs=self._excluded_count,
            device=device,
        )
        writer = self._writer(state, contacts)
        self._narrow(writer)
        self._soft(state, contacts, margin)

    def _writer(self, state, contacts) -> ContactWriterData:
        model = self.model
        writer = ContactWriterData()
        writer.contact_max = contacts.rigid_contact_max
        writer.body_q = state.body_q
        writer.shape_body = model.shape_body
        writer.shape_gap = model.shape_gap
        writer.contact_count = contacts.rigid_contact_count
        writer.out_shape0 = contacts.rigid_contact_shape0
        writer.out_shape1 = contacts.rigid_contact_shape1
        writer.out_point0 = contacts.rigid_contact_point0
        writer.out_point1 = contacts.rigid_contact_point1
        writer.out_offset0 = contacts.rigid_contact_offset0
        writer.out_offset1 = contacts.rigid_contact_offset1
        writer.out_normal = contacts.rigid_contact_normal
        writer.out_margin0 = contacts.rigid_contact_margin0
        writer.out_margin1 = contacts.rigid_contact_margin1
        writer.out_tids = contacts.rigid_contact_tids
        return writer

    def _narrow(self, writer) -> None:
        model, narrow = self.model, self.narrow_phase
        device, threads = self.device, self.num_threads
        kw = dict(device=device, block_dim=self.block_dim, record_tape=False)
        narrow._counter_array.zero_()
        wp.launch(
            self._primitive_kernel,
            dim=threads,
            inputs=[
                self.broad_phase_shape_pairs,
                self.broad_phase_pair_count,
                model.shape_type,
                self.geom_data,
                self.geom_transform,
                model.shape_source_ptr,
                model.shape_gap,
                model._shape_sdf_index,
                self._edge_range,
                writer,
                threads,
            ],
            outputs=[
                narrow.gjk_candidate_pairs,
                narrow.gjk_candidate_pairs_count,
                narrow.shape_pairs_mesh,
                narrow.shape_pairs_mesh_count,
                narrow.shape_pairs_mesh_plane,
                narrow.shape_pairs_mesh_plane_cumsum,
                narrow.shape_pairs_mesh_plane_count,
                narrow.mesh_plane_vertex_total_count,
                narrow.shape_pairs_mesh_mesh,
                narrow.shape_pairs_mesh_mesh_count,
            ],
            **kw,
        )
        wp.launch(
            self._convex_kernel,
            dim=threads,
            inputs=[
                narrow.gjk_candidate_pairs,
                narrow.gjk_candidate_pairs_count,
                model.shape_type,
                self.geom_data,
                self.geom_transform,
                model.shape_source_ptr,
                model.shape_gap,
                narrow.shape_aabb_lower,
                narrow.shape_aabb_upper,
                writer,
                threads,
            ],
            **kw,
        )
        if self._mesh:
            launch_mesh_stage(
                narrow,
                self._reducer_data,
                self.block_dim,
                threads,
                model.shape_type,
                self.geom_data,
                self.geom_transform,
                model.shape_source_ptr,
                model._shape_sdf_index,
                model.shape_gap,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                narrow.shape_voxel_resolution,
                self._texture_sdf,
                self._edge_indices,
                self._edge_range,
                writer,
                device,
            )
        if self._verify:
            launch_verify(
                narrow,
                self.broad_phase_shape_pairs,
                self.broad_phase_pair_count,
                writer,
                device,
            )

    def _soft(self, state, contacts, margin: float) -> None:
        count = self._soft_pair_count
        if not state.particle_q or not self.soft_contact_max or not count:
            return
        model, device = self.model, self.device
        shape_inputs = [
            state.particle_q,
            model.particle_radius,
            model.particle_flags,
            model.particle_world,
            state.body_q,
            model.shape_transform,
            model.shape_body,
            model.shape_type,
            model.shape_scale,
            model.shape_source_ptr,
            model.shape_world,
            margin,
            model.shape_margin,
            self.soft_contact_max,
            model.shape_flags,
        ]
        outputs = [
            contacts.soft_contact_count,
            contacts.soft_contact_particle,
            contacts.soft_contact_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            contacts.soft_contact_tids,
        ]
        if not self.prune_soft_contacts:
            wp.launch(
                create_soft_contacts,
                count,
                inputs=[self._soft_pairs, *shape_inputs],
                outputs=outputs,
                device=device,
            )
            return
        narrow = self.narrow_phase
        self._candidate_count.zero_()
        wp.launch(
            prune_soft_pairs,
            count,
            inputs=[
                self._soft_pairs,
                state.particle_q,
                model.particle_radius,
                narrow.shape_aabb_lower,
                narrow.shape_aabb_upper,
                model.shape_gap,
                margin,
                self._candidate_ids,
                self._candidate_count,
            ],
            device=device,
        )
        threads = min(count, 65536)
        wp.launch(
            create_soft_contacts_pruned,
            threads,
            inputs=[
                self._candidate_ids,
                self._candidate_count,
                threads,
                self._soft_pairs,
                *shape_inputs,
                model.shape_gap,
                narrow.shape_aabb_lower,
                narrow.shape_aabb_upper,
            ],
            outputs=outputs,
            device=device,
        )
