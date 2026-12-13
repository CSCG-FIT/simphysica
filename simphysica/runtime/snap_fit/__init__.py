"""Snap-fit (LEGO-style) brick assembly and breakage, ported from BrickSim.

BrickSim (https://github.com/intelligent-control-lab/BrickSim, commit
cbd5de3238e6) is MIT licensed; its notice is kept in ``LICENSE.BrickSim``.
"""

from .breakage import BreakageConfig, BreakageModel, BreakageSolution
from .specs import (
    DUPLO,
    LEGO,
    BrickSpec,
    BrickSystem,
    ConnectionSegment,
    measure_connection,
)
from .system import (
    BrickPart,
    SnapFitBuilder,
    SnapFitConfig,
    SnapFitEvent,
    SnapFitLayout,
    SnapFitSystem,
    seated_pose,
)
from .topology import BrickTopology, InconsistentConnectionError

__all__ = [
    "DUPLO",
    "LEGO",
    "BreakageConfig",
    "BreakageModel",
    "BreakageSolution",
    "BrickPart",
    "BrickSpec",
    "BrickSystem",
    "BrickTopology",
    "ConnectionSegment",
    "InconsistentConnectionError",
    "SnapFitBuilder",
    "SnapFitConfig",
    "SnapFitEvent",
    "SnapFitLayout",
    "SnapFitSystem",
    "measure_connection",
    "seated_pose",
]
