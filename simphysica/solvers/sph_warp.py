"""Weakly Compressible SPH (WCSPH) fluid solver implemented in NVIDIA Warp.

Uses ``wp.HashGrid`` neighbor search for per-substep density, non-pressure
forces (gravity, surface tension, viscosity), Tait equation of state, pressure
forces, and semi-implicit integration:

    1. build the spatial hash grid (cell size = support radius = 2 * particle_size)
    2. compute density        rho_i = rho0 * V * (W(0) + sum_j W(|x_ij|))
    3. non-pressure forces     gravity + surface tension + viscosity
    4. equation of state       rho_i = max(rho_i, rho0);
                               p_i = stiffness * ((rho_i / rho0)^exponent - 1)
    5. pressure forces         a_i += -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) grad W
    6. integrate velocity      v_i += dt * a_i
    7. integrate position      x_i += dt * v_i, then clamp to the cube domain
                               (restitution = 0: normal velocity is zeroed)
"""

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

PI = wp.constant(math.pi)


# ----------------------------------------------------------------------------
# Smoothing kernel (cubic spline)
# ----------------------------------------------------------------------------
@wp.func
def cubic_kernel(r_norm: float, h: float):
    res = 0.0
    k = 8.0 / (PI * h * h * h)
    q = r_norm / h
    if q <= 1.0:
        if q <= 0.5:
            q2 = q * q
            q3 = q2 * q
            res = k * (6.0 * q3 - 6.0 * q2 + 1.0)
        else:
            t = 1.0 - q
            res = 2.0 * k * t * t * t
    return res


@wp.func
def cubic_kernel_derivative(r: wp.vec3, h: float):
    res = wp.vec3(0.0, 0.0, 0.0)
    r_norm = wp.length(r)
    k = 8.0 / (PI * h * h * h)
    q = r_norm / h
    if r_norm > 1.0e-5 and q <= 1.0:
        grad_q = r / (r_norm * h)
        if q <= 0.5:
            res = 6.0 * k * q * (3.0 * q - 2.0) * grad_q
        else:
            t = 1.0 - q
            res = -6.0 * k * t * t * grad_q
    return res


# ----------------------------------------------------------------------------
# Solver kernels
# ----------------------------------------------------------------------------
@wp.kernel
def compute_density(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    volume: float,
    rho0: float,
    h: float,
    query_radius: wp.array(dtype=float),
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]

    # Base density from the kernel evaluated at distance 0 (self contribution).
    den = volume * cubic_kernel(0.0, h)

    neighbors = wp.hash_grid_query(grid, x_i, query_radius[0])
    for j in neighbors:
        if j != i:
            d = wp.length(x_i - x[j])
            if d < h:
                den += volume * cubic_kernel(d, h)

    rho[i] = den * rho0


@wp.kernel
def compute_non_pressure_forces(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    acc: wp.array(dtype=wp.vec3),
    gravity: wp.vec3,
    mass: float,
    mu: float,
    gamma: float,
    particle_size: float,
    h: float,
    query_radius: wp.array(dtype=float),
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x_i = x[i]
    v_i = v[i]

    a = gravity
    visc_d = 2.0 * (3.0 + 2.0)  # == 10, 3D SPH viscosity factor

    neighbors = wp.hash_grid_query(grid, x_i, query_radius[0])
    for j in neighbors:
        if j != i:
            d_ij = x_i - x[j]
            dist = wp.length(d_ij)
            if dist < h:
                # Surface tension (cohesion). Clamp the distance to particle_size.
                eff = max(dist, particle_size)
                a -= gamma / mass * mass * d_ij * cubic_kernel(eff, h)

                # Viscosity.
                v_ij = wp.dot(v_i - v[j], d_ij)
                rho_j = rho[j]
                a += (
                    visc_d
                    * mu
                    * (mass / rho_j)
                    * v_ij
                    / (dist * dist + 0.01 * h * h)
                    * cubic_kernel_derivative(d_ij, h)
                )

    acc[i] = a


@wp.kernel
def compute_pressure_eos(
    rho: wp.array(dtype=float),
    p: wp.array(dtype=float),
    rho0: float,
    stiffness: float,
    exponent: float,
):
    tid = wp.tid()
    rho_i = wp.max(rho[tid], rho0)  # clamp so fluid can only push, not pull
    rho[tid] = rho_i
    p[tid] = stiffness * (wp.pow(rho_i / rho0, exponent) - 1.0)


@wp.kernel
def compute_pressure_forces(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=float),
    p: wp.array(dtype=float),
    acc: wp.array(dtype=wp.vec3),
    mass: float,
    h: float,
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
            dist = wp.length(d_ij)
            if dist < h:
                rho_j = rho[j]
                dp_j = p[j] / (rho_j * rho_j)
                # -m_j (dp_i + dp_j) grad W,   with m_j = rho0_j * volume.
                a -= mass * (dp_i + dp_j) * cubic_kernel_derivative(d_ij, h)

    acc[i] = acc[i] + a


@wp.kernel
def integrate_velocity(
    v: wp.array(dtype=wp.vec3), acc: wp.array(dtype=wp.vec3), dt: float
):
    tid = wp.tid()
    v[tid] = v[tid] + dt * acc[tid]


@wp.kernel
def add_external_forces_to_acceleration(
    acc: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.vec3),
    mass: float,
):
    tid = wp.tid()
    acc[tid] = acc[tid] + forces[tid] / mass


@wp.kernel
def integrate_position(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    dt: float,
    lower: wp.vec3,
    upper: wp.vec3,
    max_velocity: float,
):
    tid = wp.tid()
    new_v = v[tid]
    speed = wp.length(new_v)
    if max_velocity > 0.0 and speed > max_velocity:
        new_v = new_v * (max_velocity / speed)
    new_x = x[tid] + dt * new_v

    # Cube boundary with restitution = 0: zero the velocity component that is
    # leaving the domain, then clamp the position back inside.
    for k in range(3):
        if (new_x[k] >= upper[k] and new_v[k] >= 0.0) or (
            new_x[k] <= lower[k] and new_v[k] <= 0.0
        ):
            new_v[k] = 0.0
        new_x[k] = wp.min(wp.max(new_x[k], lower[k]), upper[k])

    v[tid] = new_v
    x[tid] = new_x


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
@dataclass
class WCSPHParams:
    particle_size: float = 0.01
    rho0: float = 1000.0
    stiffness: float = 50000.0
    exponent: float = 7.0
    mu: float = 0.005
    gamma: float = 0.01
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    lower_bound: tuple[float, float, float] = (-0.5, -0.5, 0.0)
    upper_bound: tuple[float, float, float] = (0.5, 0.5, 1.0)
    max_velocity: float | None = None

    @property
    def support_radius(self) -> float:
        return 2.0 * self.particle_size

    @property
    def particle_volume(self) -> float:
        return 0.8 * self.particle_size**3  # empirical SPH packing volume factor

    @property
    def mass(self) -> float:
        return self.particle_volume * self.rho0


class WCSPHSolver:
    """Warp WCSPH solver over a fixed set of fluid particles."""

    def __init__(
        self,
        positions: np.ndarray,
        params: WCSPHParams,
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

        # Warp wraps cell coordinates into a hash table; these dimensions are
        # not simulation bounds. Kernels reject aliased candidates by distance.
        # Bound empty buckets by the sample count: a 2 m domain at 2 mm sample
        # spacing otherwise clears hundreds of MB on every fluid microstep.
        lo = np.array(params.lower_bound)
        hi = np.array(params.upper_bound)
        dims = np.maximum(np.ceil((hi - lo) / h).astype(int), 1)
        dims = np.minimum(dims, max(16, int(np.ceil(2 * np.cbrt(self.n)))))
        self.grid = wp.HashGrid(
            int(dims[0]),
            int(dims[1]),
            int(dims[2]),
            device=self.device,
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
        self.compute_density_and_non_pressure_forces(build_grid)
        self.compute_pressure_forces_from_eos()

    def compute_density_and_non_pressure_forces(self, build_grid: bool = True):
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

    def compute_pressure_forces_from_eos(self):
        p = self.params
        wp.launch(
            compute_pressure_eos,
            dim=self.n,
            inputs=[self.rho, self.p, p.rho0, p.stiffness, p.exponent],
            device=self.device,
        )
        wp.launch(
            compute_pressure_forces,
            dim=self.n,
            inputs=[self.grid.id, self.x, self.rho, self.p, self.acc, p.mass, self._h],
            device=self.device,
        )

    def integrate(self, dt: float, external_forces: wp.array | None = None):
        if external_forces is not None:
            wp.launch(
                add_external_forces_to_acceleration,
                dim=self.n,
                inputs=[self.acc, external_forces, self.params.mass],
                device=self.device,
            )
        wp.launch(
            integrate_velocity,
            dim=self.n,
            inputs=[self.v, self.acc, dt],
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
