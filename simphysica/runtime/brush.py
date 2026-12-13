"""Reusable measured-pose ink brush; metres, seconds, world Z-up paper plane.

The dense ink atlas and reduced bristle state live on the selected Warp device.
Queries ending in ``_numpy`` synchronize and return independent CPU copies.
No robot, scene, reward, target character, renderer, or hardware is accessed.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BrushConfig:
    origin_m: tuple[float, float] = (0.0, 0.0)
    shape: tuple[int, int] = (256, 256)
    pixels_per_m: float = 2000.0
    paper_z_m: float = 0.0
    bristles: int = 32
    relaxation_s: float = 0.04
    drag_s: float = 0.035
    plasticity: float = 0.2
    depletion: float = 0.02
    ink_rate: float = 45.0
    max_depth_m: float = 0.006
    max_tilt_rad: float = math.pi / 3
    seed: int = 0
    initial_ink: float = 1.0

    def __post_init__(self):
        if len(self.shape) != 2 or any(
            not isinstance(n, int) or n <= 0 for n in self.shape
        ):
            raise ValueError("shape must contain two positive integers")
        if not isinstance(self.bristles, int) or self.bristles < 4:
            raise ValueError("bristles must be an integer >= 4")
        values = [
            *self.origin_m,
            self.pixels_per_m,
            self.paper_z_m,
            self.relaxation_s,
            self.drag_s,
            self.plasticity,
            self.depletion,
            self.ink_rate,
            self.max_depth_m,
            self.max_tilt_rad,
            self.initial_ink,
        ]
        if len(self.origin_m) != 2 or not np.isfinite(values).all():
            raise ValueError("brush parameters must be finite")
        if (
            min(self.pixels_per_m, self.relaxation_s, self.ink_rate, self.max_depth_m)
            <= 0
        ):
            raise ValueError(
                "resolution, relaxation, ink rate and max depth must be positive"
            )
        if (
            self.drag_s < 0
            or self.depletion < 0
            or not 0 <= self.plasticity <= 1
            or not 0 < self.max_tilt_rad < math.pi / 2
            or not 0 <= self.initial_ink <= 1
        ):
            raise ValueError("invalid drag/depletion/plasticity/tilt/initial ink")


class BrushSimulation:
    """Deterministic reduced bundle with pressure spread and frictional memory.

    ``step`` consumes the physical brush's undeformed tip and shaft axis pointing
    away from paper. The caller advances the rigid solver separately. Input must
    be actual measured poses (or explicitly labeled external tool experiments).
    """

    def __init__(self, config: BrushConfig = BrushConfig(), *, device="cuda:0"):
        import warp as wp

        self.config = config
        self.device = wp.get_device(device)
        self._closed = False
        n = config.bristles
        phase = np.arange(n, dtype=float) * (math.pi * (3 - math.sqrt(5)))
        radius = np.sqrt((np.arange(n) + 0.5) / n)
        rest = np.column_stack((radius * np.cos(phase), radius * np.sin(phase)))
        self._rest = wp.array(rest, dtype=wp.vec2, device=self.device)
        self._position = wp.zeros(n, dtype=wp.vec2, device=self.device)
        self._previous = wp.zeros(n, dtype=wp.vec2, device=self.device)
        self._bend = wp.zeros(n, dtype=wp.vec2, device=self.device)
        self._plastic = wp.zeros(n, dtype=wp.vec2, device=self.device)
        rng = np.random.default_rng(config.seed)
        self._initial_wetness = (rng.uniform(0.8, 1.0, n) * config.initial_ink).astype(
            np.float32
        )
        self._wetness = wp.array(self._initial_wetness, device=self.device)
        self._amount = wp.zeros(n, dtype=wp.float32, device=self.device)
        self._opacity = wp.zeros(config.shape, dtype=wp.float32, device=self.device)
        self.time = 0.0
        self.contact = False
        self._tip = None
        self.frame = 0

    def _check_open(self):
        if self._closed:
            raise RuntimeError("brush is closed")

    def step(self, tip_position_m, shaft_axis, dt_s):
        import warp as wp

        from simphysica.solvers.brush_warp import deposit_ink, update_bristles

        self._check_open()
        tip, axis = np.asarray(tip_position_m, float), np.asarray(shaft_axis, float)
        if (
            tip.shape != (3,)
            or axis.shape != (3,)
            or not np.isfinite(np.r_[tip, axis, dt_s]).all()
        ):
            raise ValueError("tip and shaft axis must be finite 3-vectors")
        if not 0 < dt_s <= 0.1 or not np.isclose(np.linalg.norm(axis), 1.0, atol=1e-5):
            raise ValueError("dt must be in (0, 0.1] and shaft axis must be normalized")
        cfg = self.config
        depth = cfg.paper_z_m - tip[2]
        touching = 0 < depth <= cfg.max_depth_m and axis[2] >= math.cos(
            cfg.max_tilt_rad
        )
        velocity = (
            np.zeros(2) if self._tip is None else (tip[:2] - self._tip[:2]) / dt_s
        )
        wp.launch(
            update_bristles,
            cfg.bristles,
            inputs=[
                self._rest,
                self._position,
                self._previous,
                self._bend,
                self._plastic,
                self._wetness,
                self._amount,
                wp.vec3(*tip),
                wp.vec3(*axis),
                wp.vec2(*velocity),
                float(max(depth, 0)),
                float(dt_s),
                cfg.relaxation_s,
                cfg.drag_s,
                cfg.plasticity,
                cfg.depletion,
                cfg.ink_rate,
                int(touching),
                int(self.contact),
            ],
            device=self.device,
        )
        if touching:
            width = 0.002 + 0.01 * (depth / 0.005) ** 0.6
            footprint = max(0.00055, width / math.sqrt(cfg.bristles) * 0.85)
            wp.launch(
                deposit_ink,
                cfg.shape,
                inputs=[
                    self._opacity,
                    self._previous,
                    self._position,
                    self._amount,
                    wp.vec2(*cfg.origin_m),
                    cfg.pixels_per_m,
                    float(footprint),
                ],
                device=self.device,
            )
        self.contact = touching
        self._tip = tip.copy()
        self.time += dt_s
        self.frame += 1

    def opacity_numpy(self):
        """Synchronized independent float32 atlas, shape=(x_pixels,y_pixels)."""
        self._check_open()
        return self._opacity.numpy().copy()

    def state_numpy(self):
        """Synchronized copies of bristle positions (m), bend (m), and ink [0,1]."""
        self._check_open()
        return {
            "position_m": self._position.numpy().copy(),
            "bend_m": self._bend.numpy().copy(),
            "plastic_m": self._plastic.numpy().copy(),
            "wetness": self._wetness.numpy().copy(),
            "contact": self.contact,
            "time_s": self.time,
            "frame": self.frame,
        }

    def reset(self):
        self._check_open()
        for buffer in [
            self._position,
            self._previous,
            self._bend,
            self._plastic,
            self._amount,
            self._opacity,
        ]:
            buffer.zero_()
        self._wetness.assign(self._initial_wetness)
        self.time, self.frame, self.contact, self._tip = 0.0, 0, False, None

    def close(self):
        self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()
