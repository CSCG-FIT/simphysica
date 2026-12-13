"""Small dense convex QP solver following the OSQP ADMM algorithm.

BrickSim solves its breakage problems with the OSQP C library. The problems
here have at most a few hundred variables, so this module reproduces the same
operator-splitting iteration (Stellato et al., 2020) with dense NumPy linear
algebra instead of adding a native dependency: modified Ruiz equilibration,
per-row step sizes, over-relaxation, adaptive ``rho`` and OSQP's unscaled
termination test.

Solves ``min 0.5 x'Px + q'x`` subject to ``l <= Cx <= u``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_SIGMA = 1.0e-6
_ALPHA = 1.6
_RHO_MIN = 1.0e-6
_RHO_MAX = 1.0e6
_RHO_EQUALITY_SCALE = 1.0e3
_RHO_ADAPT_INTERVAL = 25
_RHO_ADAPT_TOLERANCE = 5.0
_SCALING_ITERATIONS = 10
_SCALING_MIN = 1.0e-4
_SCALING_MAX = 1.0e4
_INFINITY = 1.0e30


@dataclass(frozen=True)
class QPSettings:
    eps_abs: float = 1.0e-4
    eps_rel: float = 1.0e-4
    max_iter: int = 10_000
    rho: float = 0.1


@dataclass(frozen=True)
class QPResult:
    x: np.ndarray
    y: np.ndarray
    rho: float
    converged: bool
    iterations: int


def _inf_norm_columns(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros(matrix.shape[1])
    return np.max(np.abs(matrix), axis=0)


def _inf_norm_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros(matrix.shape[0])
    return np.max(np.abs(matrix), axis=1)


def _norm(vector: np.ndarray) -> float:
    return float(np.max(np.abs(vector))) if vector.size else 0.0


def _limit(values: np.ndarray) -> np.ndarray:
    # OSQP's limit_scaling: tiny norms mean an empty row/column, not a huge scale.
    values = np.where(values < _SCALING_MIN, 1.0, values)
    return np.minimum(values, _SCALING_MAX)


class DenseQP:
    """One QP structure; bounds and ``q`` can change between solves."""

    def __init__(
        self,
        P: np.ndarray,
        C: np.ndarray,
        settings: QPSettings = QPSettings(),
    ) -> None:
        P = np.asarray(P, dtype=float)
        C = np.asarray(C, dtype=float)
        n = P.shape[0]
        if P.shape != (n, n) or C.ndim != 2 or C.shape[1] != n:
            raise ValueError("P must be square and C must have P's column count")
        if not np.allclose(P, P.T, atol=1e-12):
            raise ValueError("P must be symmetric")
        self.settings = settings
        self._n = n
        self._m = C.shape[0]

        D = np.ones(n)
        E = np.ones(self._m)
        c = 1.0
        P_scaled = P.copy()
        C_scaled = C.copy()
        for _ in range(_SCALING_ITERATIONS):
            column = np.maximum(
                _inf_norm_columns(P_scaled), _inf_norm_columns(C_scaled)
            )
            delta_x = 1.0 / np.sqrt(_limit(column))
            delta_y = 1.0 / np.sqrt(_limit(_inf_norm_rows(C_scaled)))
            P_scaled = delta_x[:, None] * P_scaled * delta_x[None, :]
            C_scaled = delta_y[:, None] * C_scaled * delta_x[None, :]
            D *= delta_x
            E *= delta_y
            mean_column = float(np.mean(_inf_norm_columns(P_scaled))) if n else 0.0
            gamma = 1.0 / float(_limit(np.array([max(mean_column, 0.0)]))[0])
            P_scaled *= gamma
            c *= gamma
        self._P = P_scaled
        self._C = C_scaled
        self._D = D
        self._E = E
        self._cost_scale = c
        self._rho = float(settings.rho)
        self._rho_vector: np.ndarray | None = None
        self._kkt_inverse: np.ndarray | None = None
        self._bounds_key: tuple | None = None

    def _factor(self, lower: np.ndarray, upper: np.ndarray) -> None:
        rho = np.full(self._m, self._rho)
        equality = np.abs(upper - lower) < 1.0e-9
        free = (lower <= -_INFINITY) & (upper >= _INFINITY)
        rho[equality] = self._rho * _RHO_EQUALITY_SCALE
        rho[free] = _RHO_MIN
        self._rho_vector = rho
        kkt = self._P + _SIGMA * np.eye(self._n) + self._C.T @ (rho[:, None] * self._C)
        self._kkt_inverse = np.linalg.inv(kkt)

    def solve(
        self,
        q: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        y0: np.ndarray | None = None,
    ) -> QPResult:
        settings = self.settings
        q = np.asarray(q, dtype=float)
        lower = np.clip(np.asarray(lower, dtype=float), -_INFINITY, _INFINITY)
        upper = np.clip(np.asarray(upper, dtype=float), -_INFINITY, _INFINITY)
        if np.any(lower > upper):
            raise ValueError("QP lower bounds exceed upper bounds")
        D, E, c = self._D, self._E, self._cost_scale
        q_scaled = c * D * q
        # Infinite bounds must stay infinite after scaling.
        lower_scaled = np.where(lower <= -_INFINITY, -_INFINITY, E * lower)
        upper_scaled = np.where(upper >= _INFINITY, _INFINITY, E * upper)
        key = (
            tuple(np.abs(upper - lower) < 1.0e-9),
            tuple((lower <= -_INFINITY) & (upper >= _INFINITY)),
        )
        if self._kkt_inverse is None or key != self._bounds_key:
            self._factor(lower_scaled, upper_scaled)
            self._bounds_key = key

        x = np.zeros(self._n) if x0 is None else np.asarray(x0, float) / D
        y = np.zeros(self._m) if y0 is None else np.asarray(y0, float) * c / E
        z = np.clip(self._C @ x, lower_scaled, upper_scaled)

        P, C = self._P, self._C
        converged = False
        iteration = 0
        for iteration in range(1, settings.max_iter + 1):
            rho = self._rho_vector
            rhs = _SIGMA * x - q_scaled + C.T @ (rho * z - y)
            x_tilde = self._kkt_inverse @ rhs
            z_tilde = C @ x_tilde
            x_next = _ALPHA * x_tilde + (1.0 - _ALPHA) * x
            z_relaxed = _ALPHA * z_tilde + (1.0 - _ALPHA) * z
            z_next = np.clip(z_relaxed + y / rho, lower_scaled, upper_scaled)
            y = y + rho * (z_relaxed - z_next)
            x, z = x_next, z_next

            check = iteration % _RHO_ADAPT_INTERVAL == 0 or iteration == 1
            if not check:
                continue
            Cx = C @ x
            Px = P @ x
            Cty = C.T @ y
            primal = _norm((Cx - z) / E)
            primal_scale = max(_norm(Cx / E), _norm(z / E))
            dual = _norm((Px + q_scaled + Cty) / D) / c
            dual_scale = max(_norm(Px / D), _norm(Cty / D), _norm(q_scaled / D)) / c
            primal_ok = primal <= settings.eps_abs + settings.eps_rel * primal_scale
            dual_ok = dual <= settings.eps_abs + settings.eps_rel * dual_scale
            if primal_ok and dual_ok:
                converged = True
                break
            # OSQP's adaptive rho uses the scaled residual ratio.
            primal_ratio = _norm(Cx - z) / max(_norm(Cx), _norm(z), 1e-30)
            dual_ratio = _norm(Px + q_scaled + Cty) / max(
                _norm(Px), _norm(Cty), _norm(q_scaled), 1e-30
            )
            if dual_ratio > 0.0 and primal_ratio > 0.0:
                candidate = self._rho * np.sqrt(primal_ratio / dual_ratio)
                candidate = float(np.clip(candidate, _RHO_MIN, _RHO_MAX))
                if (
                    candidate > self._rho * _RHO_ADAPT_TOLERANCE
                    or candidate < self._rho / _RHO_ADAPT_TOLERANCE
                ):
                    self._rho = candidate
                    self._factor(lower_scaled, upper_scaled)
        return QPResult(
            x=D * x,
            y=E * y / c,
            rho=self._rho,
            converged=converged,
            iterations=iteration,
        )
