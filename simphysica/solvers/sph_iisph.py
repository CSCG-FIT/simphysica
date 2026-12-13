# ruff: noqa: UP018, RUF046
# Warp uses explicit casts to declare mutable kernel locals.
"""IISPH (implicit incompressible SPH) fluid solver in NVIDIA Warp.

Implements the pressure solve of Ihmsen et al., "Implicit Incompressible SPH"
(IEEE TVCG 2014), on the same particle model, cubic kernel, viscosity,
surface tension and cube domain as :mod:`sph_warp`. Instead of the weakly
compressible equation of state, every substep solves a pressure Poisson
equation by relaxed Jacobi iterations until the predicted density error is
below a tolerance, so the fluid stays within a fraction of a percent of its
rest density at time steps 10-20 times larger than WCSPH allows.

Per substep, with ``dt`` and non-pressure acceleration ``a`` (gravity,
viscosity, surface tension and the caller's external forces):

    1. rho_i   = m sum_j W_ij                           (self term included)
    2. v*_i    = v_i + dt a_i
    3. d_ii    = -dt^2 sum_j (m / rho_i^2) grad W_ij
       rho*_i  = rho_i + dt sum_j m (v*_i - v*_j) . grad W_ij
       a_ii    = sum_j m (d_ii - d_ji) . grad W_ij,  d_ji = dt^2 (m / rho_i^2) grad W_ij
    4. p_i     = 0.5 p_i (warm start), then iterate
           s_i     = sum_j d_ij p_j,  d_ij = -dt^2 (m / rho_j^2) grad W_ij
           p_i    <- max(0, (1 - w) p_i + w / a_ii (rho0 - rho*_i
                       - sum_j m (s_i - d_jj p_j - s_j + d_ji p_i) . grad W_ij))
       until the largest positive density error is below the tolerance.
    5. v_i     = v*_i - dt sum_j m (p_i / rho_i^2 + p_j / rho_j^2) grad W_ij
    6. x_i    += dt v_i, clamped to the cube domain (restitution 0)

Negative pressures are clamped to zero (free surface). Boundaries are the
caller's contact forces (see ``sph_rigid_coupling``) and the cube domain; there
are no boundary particles, so walls act through the predicted velocity only.
Coordinates are metres, kilograms and seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .sph_warp import (
    WCSPHParams,
    add_external_forces_to_acceleration,
    compute_density,
    compute_non_pressure_forces,
    cubic_kernel_derivative,
    integrate_position,
)


@wp.kernel
def predict_velocity(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    acc: wp.array(dtype=wp.vec3),
    v_adv: wp.array(dtype=wp.vec3),
    p: wp.array(dtype=float),
    dt: float,
    lower: wp.vec3,
    upper: wp.vec3,
):
    tid = wp.tid()
    predicted = v[tid] + dt * acc[tid]
    # The cube domain stops samples with restitution 0 (integrate_position);
    # the prediction must see that wall, or the pressure solve lets a resting
    # column fall through its own bottom layer.
    x_i = x[tid]
    for k in range(3):
        next_k = x_i[k] + dt * predicted[k]
        if (next_k <= lower[k] and predicted[k] < 0.0) or (
            next_k >= upper[k] and predicted[k] > 0.0
        ):
            predicted[k] = 0.0
    v_adv[tid] = predicted
    # Warm start from half of the previous pressure (Ihmsen et al. 2014).
    p[tid] = 0.5 * p[tid]


@wp.kernel
def compute_advection_terms(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v_adv: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    d_ii: wp.array(dtype=wp.vec3),
    rho_adv: wp.array(dtype=float),
    a_ii: wp.array(dtype=float),
    mass: float,
    h: float,
    dt: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    rho_i = rho[i]
    dt2 = dt * dt
    factor_i = dt2 * mass / (rho_i * rho_i)

    d = wp.vec3(0.0, 0.0, 0.0)
    neighbors = wp.hash_grid_query(grid, x_i, h)
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            if wp.length(d_ij) < h:
                d -= factor_i * cubic_kernel_derivative(d_ij, h)
    d_ii[i] = d

    density_change = float(0.0)
    diag = float(0.0)
    v_i = v_adv[i]
    neighbors = wp.hash_grid_query(grid, x_i, h)
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            if wp.length(d_ij) < h:
                grad = cubic_kernel_derivative(d_ij, h)
                density_change += mass * wp.dot(v_i - v_adv[j], grad)
                # d_ji = dt^2 (m / rho_i^2) grad W_ij, since grad W_ji = -grad W_ij.
                diag += mass * wp.dot(d - factor_i * grad, grad)
    rho_adv[i] = rho_i + dt * density_change
    a_ii[i] = diag


@wp.kernel
def compute_dij_pj(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    p: wp.array(dtype=float),
    sum_dij_pj: wp.array(dtype=wp.vec3),
    mass: float,
    h: float,
    dt: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    dt2 = dt * dt
    s = wp.vec3(0.0, 0.0, 0.0)
    neighbors = wp.hash_grid_query(grid, x_i, h)
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            if wp.length(d_ij) < h:
                rho_j = rho[j]
                s -= (
                    dt2
                    * mass
                    / (rho_j * rho_j)
                    * p[j]
                    * cubic_kernel_derivative(d_ij, h)
                )
    sum_dij_pj[i] = s


@wp.kernel
def update_pressure(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    rho_adv: wp.array(dtype=float),
    d_ii: wp.array(dtype=wp.vec3),
    a_ii: wp.array(dtype=float),
    sum_dij_pj: wp.array(dtype=wp.vec3),
    p: wp.array(dtype=float),
    p_next: wp.array(dtype=float),
    density_error: wp.array(dtype=float),
    mass: float,
    h: float,
    dt: float,
    rho0: float,
    omega: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    rho_i = rho[i]
    p_i = p[i]
    s_i = sum_dij_pj[i]
    factor_i = dt * dt * mass / (rho_i * rho_i)

    total = float(0.0)
    neighbors = wp.hash_grid_query(grid, x_i, h)
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            if wp.length(d_ij) < h:
                grad = cubic_kernel_derivative(d_ij, h)
                d_ji = factor_i * grad
                total += mass * wp.dot(
                    s_i - d_ii[j] * p[j] - (sum_dij_pj[j] - d_ji * p_i), grad
                )
    b = rho0 - rho_adv[i]
    diag = a_ii[i]
    new_p = 0.0
    if wp.abs(diag) > 1.0e-9:
        new_p = wp.max((1.0 - omega) * p_i + omega / diag * (b - total), 0.0)
    p_next[i] = new_p
    # Predicted density with the new pressure, relative to rest density; only
    # compression counts as error, a free surface may stay under-dense. The
    # worst sample decides convergence: a mean would let the many surface
    # samples hide a compressed interior.
    residual = diag * new_p + total - b
    wp.atomic_max(density_error, 0, wp.max(residual, 0.0) / rho0)


@wp.kernel
def cache_pressure_neighbors(
    grid: wp.uint64,
    x: wp.array[wp.vec3],
    h: float,
    ids: wp.array2d[int],
    gradients: wp.array2d[wp.vec3],
    counts: wp.array[int],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    count = int(0)
    for j in wp.hash_grid_query(grid, x[i], h):
        if j != i:
            delta = x[i] - x[j]
            if wp.length(delta) < h:
                if count < ids.shape[1]:
                    ids[i, count] = j
                    gradients[i, count] = cubic_kernel_derivative(delta, h)
                count += 1
    # Overflow particles use the original traversal for every iteration.
    counts[i] = count


@wp.kernel
def compute_dij_pj_cached(
    neighbor_ids: wp.array2d[int],
    neighbor_grad: wp.array2d[wp.vec3],
    neighbor_count: wp.array[int],
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    p: wp.array(dtype=float),
    sum_dij_pj: wp.array(dtype=wp.vec3),
    mass: float,
    h: float,
    dt: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    dt2 = dt * dt
    s = wp.vec3(0.0, 0.0, 0.0)
    if neighbor_count[i] <= neighbor_ids.shape[1]:
        for k in range(neighbor_count[i]):
            j = neighbor_ids[i, k]
            rho_j = rho[j]
            s -= dt2 * mass / (rho_j * rho_j) * p[j] * neighbor_grad[i, k]
    else:
        neighbors = wp.hash_grid_query(grid, x_i, h)
        for j in neighbors:
            if j != i:
                d_ij = x_i - x[j]
                if wp.length(d_ij) < h:
                    rho_j = rho[j]
                    s -= (
                        dt2
                        * mass
                        / (rho_j * rho_j)
                        * p[j]
                        * cubic_kernel_derivative(d_ij, h)
                    )
    sum_dij_pj[i] = s


@wp.kernel
def update_pressure_cached(
    neighbor_ids: wp.array2d[int],
    neighbor_grad: wp.array2d[wp.vec3],
    neighbor_count: wp.array[int],
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    rho_adv: wp.array(dtype=float),
    d_ii: wp.array(dtype=wp.vec3),
    a_ii: wp.array(dtype=float),
    sum_dij_pj: wp.array(dtype=wp.vec3),
    p: wp.array(dtype=float),
    p_next: wp.array(dtype=float),
    density_error: wp.array(dtype=float),
    mass: float,
    h: float,
    dt: float,
    rho0: float,
    omega: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    rho_i = rho[i]
    p_i = p[i]
    s_i = sum_dij_pj[i]
    factor_i = dt * dt * mass / (rho_i * rho_i)

    total = float(0.0)
    if neighbor_count[i] <= neighbor_ids.shape[1]:
        for k in range(neighbor_count[i]):
            j = neighbor_ids[i, k]
            grad = neighbor_grad[i, k]
            d_ji = factor_i * grad
            total += mass * wp.dot(
                s_i - d_ii[j] * p[j] - (sum_dij_pj[j] - d_ji * p_i), grad
            )
    else:
        neighbors = wp.hash_grid_query(grid, x_i, h)
        for j in neighbors:
            if j != i:
                d_ij = x_i - x[j]
                if wp.length(d_ij) < h:
                    grad = cubic_kernel_derivative(d_ij, h)
                    d_ji = factor_i * grad
                    total += mass * wp.dot(
                        s_i - d_ii[j] * p[j] - (sum_dij_pj[j] - d_ji * p_i), grad
                    )
    b = rho0 - rho_adv[i]
    diag = a_ii[i]
    new_p = 0.0
    if wp.abs(diag) > 1.0e-9:
        new_p = wp.max((1.0 - omega) * p_i + omega / diag * (b - total), 0.0)
    p_next[i] = new_p
    # Predicted density with the new pressure, relative to rest density; only
    # compression counts as error, a free surface may stay under-dense. The
    # worst sample decides convergence: a mean would let the many surface
    # samples hide a compressed interior.
    residual = diag * new_p + total - b
    wp.atomic_max(density_error, 0, wp.max(residual, 0.0) / rho0)


@wp.kernel
def apply_pressure_acceleration(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    p: wp.array(dtype=float),
    v_adv: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    mass: float,
    h: float,
    dt: float,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    rho_i = rho[i]
    dp_i = p[i] / (rho_i * rho_i)
    a = wp.vec3(0.0, 0.0, 0.0)
    neighbors = wp.hash_grid_query(grid, x_i, h)
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            if wp.length(d_ij) < h:
                rho_j = rho[j]
                a -= (
                    mass
                    * (dp_i + p[j] / (rho_j * rho_j))
                    * cubic_kernel_derivative(d_ij, h)
                )
    v[i] = v_adv[i] + dt * a


@dataclass
class IISPHParams(WCSPHParams):
    """WCSPH material and domain parameters plus the pressure solve controls.

    ``stiffness`` and ``exponent`` are unused: pressure comes from the
    implicit solve. ``density_tolerance`` is the largest positive density
    error (relative to ``rho0``) at which the Jacobi iteration stops.
    """

    max_iterations: int = 100
    min_iterations: int = 2
    density_tolerance: float = 0.001
    relaxation: float = 0.5
    fixed_iterations: int | None = None
    """Run exactly this many Jacobi iterations with no host readback, so the
    substep can be captured in a CUDA graph; ``last_density_error`` is then
    not measured (reported as NaN)."""
    neighbor_cache: bool = field(default=False, kw_only=True)
    """Reuse neighbors and gradients within one pressure solve; overflow falls back."""

    def __post_init__(self) -> None:
        if self.fixed_iterations is not None and self.fixed_iterations < 1:
            raise ValueError("IISPH fixed_iterations must be positive")
        if self.max_iterations < 1 or self.min_iterations < 1:
            raise ValueError("IISPH iteration counts must be positive")
        if self.min_iterations > self.max_iterations:
            raise ValueError("IISPH min_iterations must not exceed max_iterations")
        if not 0.0 < self.density_tolerance < 1.0:
            raise ValueError("IISPH density_tolerance must be in (0, 1)")
        if not 0.0 < self.relaxation <= 1.0:
            raise ValueError("IISPH relaxation must be in (0, 1]")


class IISPHSolver:
    """Warp IISPH solver over a fixed set of fluid particles.

    The public arrays and call sequence match :class:`WCSPHSolver`:
    ``compute_internal_forces()`` evaluates density and the non-pressure
    acceleration, ``integrate(dt, external_forces)`` adds external forces,
    solves the pressure and advances positions. ``last_iterations`` and
    ``last_density_error`` report the most recent pressure solve.
    """

    def __init__(
        self,
        positions: np.ndarray,
        params: IISPHParams,
        *,
        device: str | None = None,
        velocities: np.ndarray | None = None,
    ):
        self.params = params
        self.n = len(positions)
        self.device = wp.get_device(device)
        h = params.support_radius
        self.x = wp.array(
            positions.astype(np.float32), dtype=wp.vec3, device=self.device
        )
        self.v = (
            wp.zeros(self.n, dtype=wp.vec3, device=self.device)
            if velocities is None
            else wp.array(
                np.asarray(velocities, dtype=np.float32),
                dtype=wp.vec3,
                device=self.device,
            )
        )
        self.acc = wp.zeros(self.n, dtype=wp.vec3, device=self.device)
        self.rho = wp.zeros(self.n, dtype=float, device=self.device)
        self.p = wp.zeros(self.n, dtype=float, device=self.device)
        self.p_next = wp.zeros(self.n, dtype=float, device=self.device)
        self.v_adv = wp.zeros(self.n, dtype=wp.vec3, device=self.device)
        self.d_ii = wp.zeros(self.n, dtype=wp.vec3, device=self.device)
        self.sum_dij_pj = wp.zeros(self.n, dtype=wp.vec3, device=self.device)
        self.rho_adv = wp.zeros(self.n, dtype=float, device=self.device)
        self.a_ii = wp.zeros(self.n, dtype=float, device=self.device)
        self.density_error = wp.zeros(1, dtype=float, device=self.device)
        self.neighbor_ids = (
            wp.empty((self.n, 128), dtype=int, device=self.device)
            if params.neighbor_cache
            else None
        )
        self.neighbor_grad = (
            wp.empty((self.n, 128), dtype=wp.vec3, device=self.device)
            if params.neighbor_cache
            else None
        )
        self.neighbor_count = (
            wp.empty(self.n, dtype=int, device=self.device)
            if params.neighbor_cache
            else None
        )
        self.last_iterations = 0
        self.last_density_error = 0.0

        # Compact wrapping hash table, as in WCSPHSolver: candidates are
        # rejected by distance, so aliasing costs time but not correctness.
        lo = np.array(params.lower_bound)
        hi = np.array(params.upper_bound)
        dims = np.maximum(np.ceil((hi - lo) / h).astype(int), 1)
        dims = np.minimum(dims, max(16, int(np.ceil(2 * np.cbrt(self.n)))))
        self.grid = wp.HashGrid(
            int(dims[0]), int(dims[1]), int(dims[2]), device=self.device
        )
        self._gravity = wp.vec3(*params.gravity)
        self._lower = wp.vec3(*params.lower_bound)
        self._upper = wp.vec3(*params.upper_bound)
        self._h = h
        self.query_radius = wp.full(1, h, dtype=float, device=self.device)

    def substep(self, dt: float):
        self.compute_internal_forces()
        self.integrate(dt)

    def build_grid(self):
        """Rebuild the spatial hash from the current positions (host-driven)."""
        self.grid.build(self.x, self._h)

    def compute_internal_forces(self, build_grid: bool = True):
        """Density and non-pressure acceleration; pressure waits for ``dt``.

        ``build_grid=False`` reuses the last spatial hash: a CUDA graph cannot
        replay the rebuild, so the coupled solvers rebuild it eagerly before
        each captured substep (``prepare_substep``).
        """
        p = self.params
        if build_grid:
            self.build_grid()
        wp.launch(
            compute_density,
            dim=self.n,
            inputs=[
                self.grid.id,
                self.x,
                self.rho,
                p.particle_volume,
                p.rho0,
                self._h,
                self.query_radius,
            ],
            device=self.device,
        )
        wp.launch(
            compute_non_pressure_forces,
            dim=self.n,
            inputs=[
                self.grid.id,
                self.x,
                self.v,
                self.rho,
                self.acc,
                self._gravity,
                p.mass,
                p.mu,
                p.gamma,
                p.particle_size,
                self._h,
                self.query_radius,
            ],
            device=self.device,
        )

    def solve_pressure(self, dt: float) -> int:
        """Relaxed Jacobi iterations on the pressure Poisson equation."""
        p = self.params
        common = [self.grid.id, self.x]
        cached_common = common
        dij_kernel, pressure_kernel = compute_dij_pj, update_pressure
        if p.neighbor_cache:
            wp.launch(
                cache_pressure_neighbors,
                self.n,
                inputs=[
                    *common,
                    self._h,
                    self.neighbor_ids,
                    self.neighbor_grad,
                    self.neighbor_count,
                ],
                device=self.device,
            )
            cached_common = [
                self.neighbor_ids,
                self.neighbor_grad,
                self.neighbor_count,
                *common,
            ]
            dij_kernel, pressure_kernel = compute_dij_pj_cached, update_pressure_cached
        wp.launch(
            predict_velocity,
            dim=self.n,
            inputs=[
                self.x,
                self.v,
                self.acc,
                self.v_adv,
                self.p,
                dt,
                self._lower,
                self._upper,
            ],
            device=self.device,
        )
        wp.launch(
            compute_advection_terms,
            dim=self.n,
            inputs=[
                *common,
                self.v_adv,
                self.rho,
                self.d_ii,
                self.rho_adv,
                self.a_ii,
                p.mass,
                self._h,
                dt,
            ],
            device=self.device,
        )
        iterations = 0
        error = float("nan") if p.fixed_iterations is not None else 0.0
        limit = (
            p.fixed_iterations if p.fixed_iterations is not None else p.max_iterations
        )
        while iterations < limit:
            wp.launch(
                dij_kernel,
                dim=self.n,
                inputs=[
                    *cached_common,
                    self.rho,
                    self.p,
                    self.sum_dij_pj,
                    p.mass,
                    self._h,
                    dt,
                ],
                device=self.device,
            )
            self.density_error.zero_()
            wp.launch(
                pressure_kernel,
                dim=self.n,
                inputs=[
                    *cached_common,
                    self.rho,
                    self.rho_adv,
                    self.d_ii,
                    self.a_ii,
                    self.sum_dij_pj,
                    self.p,
                    self.p_next,
                    self.density_error,
                    p.mass,
                    self._h,
                    dt,
                    p.rho0,
                    p.relaxation,
                ],
                device=self.device,
            )
            self.p, self.p_next = self.p_next, self.p
            iterations += 1
            if p.fixed_iterations is None and iterations >= p.min_iterations:
                # One host read per iteration: the convergence test.
                error = float(self.density_error.numpy()[0])
                if error < p.density_tolerance:
                    break
        self.last_iterations = iterations
        self.last_density_error = error
        return iterations

    def integrate(self, dt: float, external_forces: wp.array | None = None):
        if dt <= 0.0:
            raise ValueError("IISPH dt must be positive")
        if external_forces is not None:
            wp.launch(
                add_external_forces_to_acceleration,
                dim=self.n,
                inputs=[self.acc, external_forces, self.params.mass],
                device=self.device,
            )
        self.solve_pressure(dt)
        wp.launch(
            apply_pressure_acceleration,
            dim=self.n,
            inputs=[
                self.grid.id,
                self.x,
                self.rho,
                self.p,
                self.v_adv,
                self.v,
                self.params.mass,
                self._h,
                dt,
            ],
            device=self.device,
        )
        wp.launch(
            integrate_position,
            dim=self.n,
            inputs=[
                self.x,
                self.v,
                dt,
                self._lower,
                self._upper,
                0.0 if self.params.max_velocity is None else self.params.max_velocity,
            ],
            device=self.device,
        )

    def positions_numpy(self) -> np.ndarray:
        return self.x.numpy()

    def velocities_numpy(self) -> np.ndarray:
        return self.v.numpy()

    def set_state(
        self, positions: np.ndarray, velocities: np.ndarray | None = None
    ) -> None:
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape != (self.n, 3) or not np.isfinite(positions).all():
            raise ValueError(f"positions must be finite with shape ({self.n}, 3)")
        self.x.assign(positions)
        if velocities is not None:
            velocities = np.asarray(velocities, dtype=np.float32)
            if velocities.shape != (self.n, 3) or not np.isfinite(velocities).all():
                raise ValueError(f"velocities must be finite with shape ({self.n}, 3)")
            self.v.assign(velocities)
        self.p.zero_()
