"""Two-way Newton/rigid rigid bodies and SPH water (WCSPH or IISPH).

Fluid microsteps integrate density, pressure, viscosity and exact Newton mesh
contacts. Their mean reaction wrench drives the rigid step. Coordinates are
metres, kilograms and seconds; no material is created, removed or reassigned.
"""

import copy
import math

import newton
import numpy as np
import warp as wp

from .rigid_solver import RigidSolver
from .sph_fluid import build_fluid_solver, fluid_contact_settings, fluid_diagnostics
from .sph_rigid_coupling import SphRigidCoupler, SphRigidCouplingParams


@wp.kernel
def _add_wrenches(
    source: wp.array(dtype=wp.spatial_vector), target: wp.array(dtype=wp.spatial_vector)
):
    i = wp.tid()
    target[i] = target[i] + source[i]


def sample_mass(model, start, stop):
    """The common mass of the water samples ``[start, stop)``."""
    masses = model.particle_mass.numpy()[start:stop]
    if (
        not np.isfinite(masses).all()
        or not np.allclose(masses, masses[0], rtol=1e-6)
        or masses[0] <= 0
    ):
        raise ValueError("SPH requires equal, positive material sample masses")
    return float(masses[0])


class FluidCoupling:
    """SPH water samples ``[start, start + count)`` and their shape contacts.

    The fluid solver, its rigid coupler and a fluid-only collision driver,
    shared by :class:`RigidSPHSolver` and ``RigidXPBDSPHSolver``. The
    driver's view keeps the shapes' particle flags but never generates
    rigid/rigid contacts, which rigid owns with the model's own flags.
    """

    def _build_fluid(self, model, config, start, count, mass, particle_flags=None):
        stop = start + count
        self.fluid = build_fluid_solver(
            config, model.particle_q.numpy()[start:stop], mass, model.device
        )
        self.fluid_dt = config.sph_dt
        self.fluid_method = config.sph_method
        # Set by the runtime when it rebuilds the spatial hash itself before
        # every substep (CUDA graph replay cannot contain the rebuild).
        self.external_grid = False
        self.coupler = SphRigidCoupler(
            self.fluid,
            model,
            particle_start=start,
            # 100 N/m holds resting water against the shell; softer springs let
            # corner samples reach the two-sided wall's far side and escape.
            # Friction is each shape's own: water shells declare none, so the
            # pour is unchanged, while spilled water stops on the table.
            params=SphRigidCouplingParams(
                contact_stiffness=100.0, contact_damping=0.02, friction=None
            ),
        )
        view = copy.copy(model)
        flags = model.shape_flags.numpy().copy()
        flags &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        view.shape_flags = wp.array(flags, dtype=wp.int32, device=model.device)
        if particle_flags is not None:
            view.particle_flags = wp.array(
                particle_flags, dtype=wp.int32, device=model.device
            )
        from .collision_pipeline import CollisionPipeline

        self.pipeline = CollisionPipeline(
            view,
            **fluid_contact_settings(self.fluid, count),
            prune_soft_contacts=config.sph_prune_contacts,
            rigid_contact_max=1,
        )
        # Newton's generic soft pipeline launches the Cartesian product with
        # every rigid shape, including hundreds of rigid-only cavity sectors.
        # Keep the water's world-compatible pairs with their original shape
        # IDs; a shape notification prunes them again before the next capture.
        pairs = self.pipeline.soft_rigid_contact_pairs.numpy()
        self._fluid_pairs = pairs[(pairs[:, 0] >= start) & (pairs[:, 0] < stop)]
        self._fluid_shape_flags = None
        self._refresh_fluid_pairs()
        self.fluid_contacts = self.pipeline.contacts()

    def _refresh_fluid_pairs(self):
        flags = self.model.shape_flags.numpy().copy()
        flags &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        if np.array_equal(flags, self._fluid_shape_flags):
            return
        self._fluid_shape_flags = flags
        self.pipeline.model.shape_flags.assign(flags)
        enabled = (flags & int(newton.ShapeFlags.COLLIDE_PARTICLES)) != 0
        # The contacts' per-thread arrays are sized for every candidate, so a
        # subset needs no new buffer.
        self.pipeline.set_soft_pairs(
            self._fluid_pairs[enabled[self._fluid_pairs[:, 1]]]
        )

    def _warm_up(self, restore):
        """One fluid substep on the scratch state: lazy allocations and kernel
        compilation must not happen inside a captured CUDA graph. ``restore``
        resets the fluid positions; the fluid arrays are re-read from the
        runtime state at every step, so the dry run leaves no trace."""
        self.pipeline.collide(self.fluid_state, self.fluid_contacts)
        self.fluid.compute_internal_forces()
        forces = self.coupler.compute_forces(
            self.fluid_state, self.fluid_contacts, self.fluid_dt
        )
        self.fluid.integrate(self.fluid_dt, forces)
        self.coupler.resolve_crossings(
            self.fluid_state, self.fluid_contacts, self.fluid_dt
        )
        restore()
        self.fluid.v.zero_()
        self.fluid_state.body_f.zero_()
        self.coupler.crossings.zero_()
        self.coupler.contact_peak.zero_()
        wp.synchronize_device(self.model.device)

    def _fluid_substeps(self, substeps, fluid_dt, wrenches, after_substep=None):
        """Advance the water ``substeps`` times, summing the mean reaction."""
        for _ in range(substeps):
            self.pipeline.collide(self.fluid_state, self.fluid_contacts)
            # With an external grid the whole rigid substep (all fluid
            # substeps) shares the hash built by prepare_substep; samples
            # move far less than a cell (2 sample sizes) per rigid substep.
            self.fluid.compute_internal_forces(build_grid=not self.external_grid)
            forces = self.coupler.compute_forces(
                self.fluid_state,
                self.fluid_contacts,
                fluid_dt,
                reaction_scale=1 / substeps,
            )
            self.fluid.integrate(fluid_dt, forces)
            self.coupler.resolve_crossings(
                self.fluid_state,
                self.fluid_contacts,
                fluid_dt,
                reaction_scale=1 / substeps,
            )
            wp.launch(
                _add_wrenches,
                dim=self.model.body_count,
                inputs=[self.coupler.reaction_wrenches, wrenches],
                device=self.model.device,
            )
            if after_substep is not None:
                after_substep()

    def get_fluid_diagnostics(self):
        return fluid_diagnostics(self.fluid, self.fluid_method, self.coupler)


class RigidSPHSolver(FluidCoupling):
    def __init__(self, model, *, config):
        if not wp.get_device(model.device).is_cuda:
            raise ValueError("rigid_sph requires a CUDA device")
        if model.particle_count == 0:
            raise ValueError("rigid_sph requires water material samples")
        self.model, self.config = model, config
        mass = sample_mass(model, 0, model.particle_count)
        self._build_fluid(model, config, 0, model.particle_count, mass)
        self.fluid_state = model.state()
        self.fluid_state.particle_q = self.fluid.x
        self.fluid_state.particle_qd = self.fluid.v
        self.rigid_solver = RigidSolver(
            model,
            use_native_contacts=config.rigid_native_contacts,
            enable_multiccd=config.enable_multiccd,
            solver=config.constraint_solver,
            integrator=config.integrator,
            cone=config.cone,
            njmax=config.njmax,
            nconmax=config.nconmax,
            iterations=config.iterations,
            ls_iterations=config.ls_iterations,
            impratio=config.impratio,
            noslip_iterations=config.noslip_iterations,
            noslip_tolerance=config.noslip_tolerance,
            block_solve=config.block_solve,
        )
        self.coupling_wrenches = wp.zeros(
            model.body_count, dtype=wp.spatial_vector, device=model.device
        )
        self._warm_up(lambda: wp.copy(self.fluid.x, self.model.particle_q))

    def prepare_substep(self, state):
        """Host-side fluid preparation for a captured substep: copy the water
        samples from ``state`` and rebuild the spatial hash, which Warp cannot
        replay inside a CUDA graph."""
        wp.copy(self.fluid.x, state.particle_q)
        self.fluid.build_grid()

    def step(self, state_in, state_out, control, contacts, dt):
        substeps = math.ceil(dt / self.fluid_dt)
        fluid_dt = dt / substeps
        # Synchronize only from the actual runtime state (also supports resets).
        wp.copy(self.fluid.x, state_in.particle_q)
        wp.copy(self.fluid.v, state_in.particle_qd)
        self.fluid_state.body_q = state_in.body_q
        self.fluid_state.body_qd = state_in.body_qd
        self.fluid_state.body_f = state_in.body_f
        self.coupling_wrenches.zero_()
        self._fluid_substeps(substeps, fluid_dt, self.coupling_wrenches)
        self.rigid_solver.step(state_in, state_out, control, contacts, dt)
        wp.copy(state_out.particle_q, self.fluid.x)
        wp.copy(state_out.particle_qd, self.fluid.v)

    def get_coupling_wrenches(self):
        return self.coupling_wrenches

    def update_contacts(self, contacts, state=None):
        self.rigid_solver.update_contacts(contacts, state)

    def notify_model_changed(self, flags):
        self.rigid_solver.notify_model_changed(flags)
        self._refresh_fluid_pairs()
