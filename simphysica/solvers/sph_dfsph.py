"""Fixed-iteration divergence-free SPH on Warp, with two-way wall coupling.

Projection equations follow Bender & Koschier, Divergence-Free SPH (2015)
(see THIRD_PARTY_NOTICES.md for Apache-2.0 attribution). Neighbor deficiency
suppresses only divergence constraints. Compression is corrected by symmetric
Jacobi velocity updates. No pressure warm start is used. Both solves have fixed
counts, permitting CUDA graph capture without a convergence host readback.
External forces enter once, before density projection, through the coupler.
"""

from dataclasses import dataclass, field

import warp as wp

from .sph_warp import (
    WCSPHParams,
    WCSPHSolver,
    add_external_forces_to_acceleration,
    compute_density,
    compute_non_pressure_forces,
    cubic_kernel_derivative,
    integrate_position,
    integrate_velocity,
)


@dataclass
class DFSPHParams(WCSPHParams):
    density_iterations: int = field(default=4, kw_only=True)
    divergence_iterations: int = field(default=2, kw_only=True)

    def __post_init__(self):
        if self.density_iterations < 1 or self.divergence_iterations < 1:
            raise ValueError("DFSPH iteration counts must be positive")


@wp.kernel
def expand_query_radius(
    x: wp.array[wp.vec3],
    grid_positions: wp.array[wp.vec3],
    h: float,
    radius: wp.array[float],
):
    i = wp.tid()
    distance = wp.length(x[i] - grid_positions[i])
    if distance > 0.0:
        # A current neighbor j was hashed at grid_positions[j]. Triangle
        # inequality bounds its old distance from current x[i] by h + |dx_j|.
        # The small margin covers float32 norm/query-boundary rounding.
        wp.atomic_max(radius, 0, h + distance * 1.0001 + 1.0e-7)


@wp.kernel
def build_neighbors(
    grid: wp.uint64,
    x: wp.array[wp.vec3],
    h: float,
    radius: wp.array[float],
    volume: float,
    ids: wp.array2d[int],
    grads: wp.array2d[wp.vec3],
    counts: wp.array[int],
    inverse: wp.array[float],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    count = int(0)
    gsum = wp.vec3(0.0)
    denom = float(0.0)
    for j in wp.hash_grid_query(grid, x[i], radius[0]):
        if j != i and wp.length(x[i] - x[j]) < h:
            g = volume * cubic_kernel_derivative(x[i] - x[j], h)
            if count < ids.shape[1]:
                ids[i, count] = j
                grads[i, count] = g
            count += 1
            gsum += g
            denom += wp.dot(g, g)
    counts[i] = count
    denom += wp.dot(gsum, gsum)
    inverse[i] = 0.0
    if denom > 1.0e-6:
        inverse[i] = 1.0 / denom


@wp.kernel
def dfsph_multiplier(
    grid: wp.uint64,
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    rho: wp.array[float],
    ids: wp.array2d[int],
    grads: wp.array2d[wp.vec3],
    counts: wp.array[int],
    inverse: wp.array[float],
    h: float,
    query_radius: wp.array[float],
    volume: float,
    rho0: float,
    dt: float,
    density: int,
    relaxation: float,
    multiplier: wp.array[float],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    rate = float(0.0)
    if counts[i] <= ids.shape[1]:
        for k in range(counts[i]):
            j = ids[i, k]
            rate += wp.dot(v[i] - v[j], grads[i, k])
    else:
        for j in wp.hash_grid_query(grid, x[i], query_radius[0]):
            if j != i and wp.length(x[i] - x[j]) < h:
                rate += wp.dot(
                    v[i] - v[j], volume * cubic_kernel_derivative(x[i] - x[j], h)
                )
    if density != 0:
        rate += (rho[i] / rho0 - 1.0) / dt
    # Free surfaces with insufficient neighbors cannot support a divergence
    # constraint; the density solve remains active there.
    if density == 0 and counts[i] < 20:
        rate = 0.0
    multiplier[i] = -relaxation * wp.max(rate, 0.0) * inverse[i]


@wp.kernel
def dfsph_correct(
    grid: wp.uint64,
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    ids: wp.array2d[int],
    grads: wp.array2d[wp.vec3],
    counts: wp.array[int],
    multiplier: wp.array[float],
    h: float,
    query_radius: wp.array[float],
    volume: float,
    threshold: float,
    result: wp.array[wp.vec3],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    dv = wp.vec3(0.0)
    if counts[i] <= ids.shape[1]:
        for k in range(counts[i]):
            j = ids[i, k]
            if wp.abs(multiplier[i] + multiplier[j]) > threshold:
                dv += (multiplier[i] + multiplier[j]) * grads[i, k]
    else:
        for j in wp.hash_grid_query(grid, x[i], query_radius[0]):
            if j != i and wp.length(x[i] - x[j]) < h:
                if wp.abs(multiplier[i] + multiplier[j]) > threshold:
                    dv += (
                        (multiplier[i] + multiplier[j])
                        * volume
                        * cubic_kernel_derivative(x[i] - x[j], h)
                    )
    result[i] = v[i] + dv


class DFSPHSolver(WCSPHSolver):
    """The common fluid arrays plus fixed density/divergence velocity solves.

    Neighbor and gradient caches hold 128 entries per particle. Overflow
    particles traverse the original hash grid; no neighbors are discarded.
    HashGrid.build remains eager, outside CUDA graph replay, as for IISPH.
    """

    def __init__(self, positions, params, *, device=None, velocities=None):
        super().__init__(positions, params, device=device, velocities=velocities)
        self.grid_positions = wp.empty(self.n, dtype=wp.vec3, device=self.device)
        self.ids = wp.empty((self.n, 128), dtype=int, device=self.device)
        self.grads = wp.empty((self.n, 128), dtype=wp.vec3, device=self.device)
        self.counts = wp.empty(self.n, dtype=int, device=self.device)
        self.inverse = wp.empty(self.n, dtype=float, device=self.device)
        self.multiplier = wp.empty(self.n, dtype=float, device=self.device)
        self.scratch = wp.empty(self.n, dtype=wp.vec3, device=self.device)

    def build_grid(self):
        super().build_grid()
        wp.copy(self.grid_positions, self.x)
        self.query_radius.fill_(self._h)

    def compute_internal_forces(self, build_grid=True):
        if build_grid:
            self.build_grid()
        else:
            self.query_radius.fill_(self._h)
            wp.launch(
                expand_query_radius,
                self.n,
                inputs=[self.x, self.grid_positions, self._h, self.query_radius],
                device=self.device,
            )
        p = self.params
        wp.launch(
            compute_density,
            self.n,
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
            build_neighbors,
            self.n,
            inputs=[
                self.grid.id,
                self.x,
                self._h,
                self.query_radius,
                p.particle_volume,
                self.ids,
                self.grads,
                self.counts,
                self.inverse,
            ],
            device=self.device,
        )

    def _project_velocity(self, dt, density, iterations):
        p = self.params
        for _ in range(iterations):
            wp.launch(
                dfsph_multiplier,
                self.n,
                inputs=[
                    self.grid.id,
                    self.x,
                    self.v,
                    self.rho,
                    self.ids,
                    self.grads,
                    self.counts,
                    self.inverse,
                    self._h,
                    self.query_radius,
                    p.particle_volume,
                    p.rho0,
                    dt,
                    density,
                    1.0,
                    self.multiplier,
                ],
                device=self.device,
            )
            wp.launch(
                dfsph_correct,
                self.n,
                inputs=[
                    self.grid.id,
                    self.x,
                    self.v,
                    self.ids,
                    self.grads,
                    self.counts,
                    self.multiplier,
                    self._h,
                    self.query_radius,
                    p.particle_volume,
                    1.0e-5 * (dt if density else 1.0),
                    self.scratch,
                ],
                device=self.device,
            )
            wp.copy(self.v, self.scratch)

    def integrate(self, dt, external_forces=None):
        if dt <= 0:
            raise ValueError("DFSPH dt must be positive")
        p = self.params
        self._project_velocity(dt, 0, p.divergence_iterations)
        wp.launch(
            compute_non_pressure_forces,
            self.n,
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
        if external_forces is not None:
            wp.launch(
                add_external_forces_to_acceleration,
                self.n,
                inputs=[self.acc, external_forces, p.mass],
                device=self.device,
            )
        wp.launch(
            integrate_velocity,
            self.n,
            inputs=[self.v, self.acc, dt],
            device=self.device,
        )
        self._project_velocity(dt, 1, p.density_iterations)
        wp.launch(
            integrate_position,
            self.n,
            inputs=[
                self.x,
                self.v,
                dt,
                self._lower,
                self._upper,
                p.max_velocity or 0.0,
            ],
            device=self.device,
        )
