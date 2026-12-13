"""rigid rigid bodies, XPBD deformables and SPH water in one Newton state.

The model's particles are split into one contiguous equal-mass water range and
all remaining deformable particles. Water particles are inactive for XPBD and
for the runtime's soft-contact pipeline, so no XPBD constraint, contact or
integration touches them. The fluid solver (WCSPH or IISPH, see
``config.sph_method``) advances only that range with its own particle/shape
contacts; its reaction wrenches are added to ``body_f`` before rigid
integrates the rigid bodies, as in :mod:`rigid_sph`.

Limitation: water and deformable particles do not interact with each other.
There is no buoyancy, drag or wetting between SPH water and XPBD materials.
"""

from __future__ import annotations

import math
import operator

import newton
import numpy as np
import warp as wp

from .rigid_sph import FluidCoupling, _add_wrenches, sample_mass
from .rigid_xpbd_coupled import RigidXPBDSolver


@wp.kernel
def _copy_range(
    source: wp.array(dtype=wp.vec3),
    target: wp.array(dtype=wp.vec3),
    start: int,
):
    i = wp.tid()
    target[start + i] = source[i]


@wp.kernel
def _gather_range(
    source: wp.array(dtype=wp.vec3),
    target: wp.array(dtype=wp.vec3),
    start: int,
):
    i = wp.tid()
    target[i] = source[start + i]


def fluid_range(config, particle_count):
    start, count = config.sph_particle_start, config.sph_particle_count
    if start is None or count is None:
        raise ValueError(
            "rigid_xpbd_sph requires sph_particle_start and sph_particle_count"
        )
    try:
        start, count = operator.index(start), operator.index(count)
    except TypeError as exc:
        raise ValueError("SPH particle range requires integer indices") from exc
    if count <= 0 or start < 0 or start + count > particle_count:
        raise ValueError("SPH particle range is outside the Newton model")
    return int(start), int(count)


def validate_particle_partition(model, start, count):
    """Check fixed elastic connectivity before either solver takes ownership."""
    stop = start + count
    if start < 0 or count <= 0 or stop > model.particle_count:
        raise ValueError("SPH particle range is outside the Newton model")
    for name, width in (("spring", 2), ("edge", 4), ("tri", 3), ("tet", 4)):
        rows = getattr(model, name + "_count")
        if not rows:
            continue
        indices = getattr(model, name + "_indices").numpy().reshape(rows, width)
        invalid = (indices < 0) | (indices >= model.particle_count)
        if name == "edge":
            # Newton uses -1 for a missing vertex opposite a boundary edge.
            invalid[:, :2] &= indices[:, :2] != -1
        if invalid.any():
            raise ValueError(f"Invalid {name} particle index in elastic connectivity")
        if np.any((indices >= start) & (indices < stop)):
            raise ValueError(f"An XPBD {name} references an SPH water particle")


def restrict_soft_pairs(collision, keep_particle, keep_shape=None):
    """Prune a collision driver's particle/shape candidates; returns the count."""
    pairs = collision.soft_rigid_contact_pairs.numpy()
    keep = keep_particle[pairs[:, 0]]
    if keep_shape is not None:
        keep &= keep_shape[pairs[:, 1]]
    return collision.set_soft_pairs(pairs[keep])


class RigidXPBDSPHSolver(FluidCoupling, RigidXPBDSolver):
    def __init__(self, model, *, config):
        start, count = fluid_range(config, model.particle_count)
        stop = start + count
        validate_particle_partition(model, start, count)
        mass = sample_mass(model, start, stop)
        # Preserve the public water flag convention used by existing runtime
        # pipelines. XPBD ownership of an admitted suffix is structural.
        flags = model.particle_flags.numpy().copy()
        flags[start:stop] &= ~np.int32(int(newton.ParticleFlags.ACTIVE))
        model.particle_flags.assign(flags)
        self.fluid_start, self.fluid_count = start, count
        super().__init__(model, config=config)

        # Fluid-only contact view: particle contacts only, water particles only.
        particle_flags = np.zeros(model.particle_count, dtype=np.int32)
        particle_flags[start:stop] = int(newton.ParticleFlags.ACTIVE)
        self._build_fluid(model, config, start, count, mass, particle_flags)
        self.fluid_state = model.state()
        self.fluid_wrenches = wp.zeros(
            model.body_count, dtype=wp.spatial_vector, device=model.device
        )
        self._warm_up(lambda: self._gather(self.fluid_state.particle_q, self.fluid.x))

    def _gather(self, source, target):
        wp.launch(
            _gather_range,
            self.fluid_count,
            inputs=[source, target, self.fluid_start],
            device=self.model.device,
        )

    def _scatter(self, source, target):
        wp.launch(
            _copy_range,
            self.fluid_count,
            inputs=[source, target, self.fluid_start],
            device=self.model.device,
        )

    def notify_model_changed(self, flags):
        super().notify_model_changed(flags)
        if flags & newton.ModelFlags.SHAPE_PROPERTIES:
            self._refresh_fluid_pairs()

    def _deformable_particle_count(self, model):
        # XPBD owns the elastic prefix: its topology and contact IDs are then
        # identical to the parent's (validated in the constructor), and water
        # never enters an XPBD state or projection.
        if not (
            self.fluid_start + self.fluid_count == model.particle_count
            and self.fluid_start > 0
            and model.world_count == 1
        ):
            raise ValueError(
                "rigid_xpbd_sph requires one world with water as the particle suffix"
            )
        return self.fluid_start

    def prepare_substep(self, state):
        """Host-side fluid preparation for a captured substep.

        Gathers the water samples from ``state`` and rebuilds the spatial
        hash: Warp's hash grid build does not replay correctly inside a CUDA
        graph, so the runtime calls this eagerly before each replay.
        """
        self._gather(state.particle_q, self.fluid.x)
        self.fluid.build_grid()

    def step(self, state_in, state_out, control, contacts, dt):
        substeps = math.ceil(dt / self.fluid_dt)
        fluid_dt = dt / substeps
        self._gather(state_in.particle_q, self.fluid.x)
        self._gather(state_in.particle_qd, self.fluid.v)
        # The fluid view reads global particle positions for its contacts.
        # Per-fluid-step collisions use global indices into this private scratch.
        # Keep the input state valid until the rigid/elastic solve finishes.
        wp.copy(self.fluid_state.particle_q, state_in.particle_q)
        self.fluid_state.body_q = state_in.body_q
        self.fluid_state.body_qd = state_in.body_qd
        self.fluid_state.body_f = state_in.body_f
        self.fluid_wrenches.zero_()
        # Contacts are generated from the global array; keep it current.
        self._fluid_substeps(
            substeps,
            fluid_dt,
            self.fluid_wrenches,
            lambda: self._scatter(self.fluid.x, self.fluid_state.particle_q),
        )
        # body_f now carries the mean fluid reaction; rigid/XPBD step next.
        super().step(state_in, state_out, control, contacts, dt)
        self._scatter(self.fluid.x, state_out.particle_q)
        self._scatter(self.fluid.v, state_out.particle_qd)
        # Report deformable proxy feedback plus the mean fluid reaction.
        wp.launch(
            _add_wrenches,
            dim=self.model.body_count,
            inputs=[self.fluid_wrenches, self.coupling_wrenches],
            device=self.model.device,
        )
