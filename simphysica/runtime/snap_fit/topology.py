"""Connection graph of snapped brick assemblies.

A simplified port of BrickSim's ``core/graph``: each part exposes exactly one
stud interface and one hole interface, so a connection segment is keyed by
the ordered pair ``(stud_part, hole_part)``. Relative poses inside a
connected component always come from the snapped segments, never from the
simulated body poses.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence

import numpy as np

from .specs import BrickSpec, ConnectionSegment, inverse

ConnectionKey = tuple[int, int]
"""``(stud_part, hole_part)``."""

_TRANSFORM_TOLERANCE = 1.0e-6


class InconsistentConnectionError(ValueError):
    """A new segment disagrees with the pose already implied by the graph."""


class BrickTopology:
    """Parts, connection segments and connected components."""

    def __init__(self, parts: Sequence[BrickSpec]) -> None:
        self._parts = tuple(parts)
        self._segments: dict[ConnectionKey, ConnectionSegment] = {}
        self._neighbors: list[set[int]] = [set() for _ in self._parts]

    @property
    def parts(self) -> tuple[BrickSpec, ...]:
        return self._parts

    @property
    def segments(self) -> dict[ConnectionKey, ConnectionSegment]:
        """Read-only view by convention; mutate through connect/disconnect."""

        return self._segments

    def segment_transform(self, key: ConnectionKey) -> np.ndarray:
        """Pose of the hole part in the stud part frame."""

        stud, hole = key
        return self._segments[key].part_transform(self._parts[stud], self._parts[hole])

    def relative_transform(self, source: int, target: int) -> np.ndarray | None:
        """Snapped pose of ``target`` in ``source``'s frame, if connected."""

        return self.component_transforms(source).get(target)

    def component(self, part: int) -> list[int]:
        return sorted(self.component_transforms(part))

    def components(self) -> list[list[int]]:
        seen: set[int] = set()
        result = []
        for part in range(len(self._parts)):
            if part in seen:
                continue
            members = self.component(part)
            seen.update(members)
            result.append(members)
        return result

    def component_transforms(self, root: int) -> dict[int, np.ndarray]:
        """Breadth-first snapped transforms of the component, in ``root``'s frame."""

        transforms = {root: np.eye(4)}
        queue = deque([root])
        while queue:
            part = queue.popleft()
            for other in sorted(self._neighbors[part]):
                if other in transforms:
                    continue
                transforms[other] = transforms[part] @ self._edge_transform(part, other)
                queue.append(other)
        return transforms

    def spanning_tree(self, root: int) -> list[tuple[int, int]]:
        """Breadth-first ``(parent, child)`` edges of the component."""

        seen = {root}
        edges = []
        queue = deque([root])
        while queue:
            part = queue.popleft()
            for other in sorted(self._neighbors[part]):
                if other in seen:
                    continue
                seen.add(other)
                edges.append((part, other))
                queue.append(other)
        return edges

    def connections_between(
        self, first: Iterable[int], second: Iterable[int]
    ) -> list[ConnectionKey]:
        first_set, second_set = set(first), set(second)
        return [
            key
            for key in self._segments
            if (key[0] in first_set and key[1] in second_set)
            or (key[0] in second_set and key[1] in first_set)
        ]

    def connect(self, key: ConnectionKey, segment: ConnectionSegment) -> None:
        stud, hole = key
        if stud == hole:
            raise ValueError("a part cannot connect to itself")
        if key in self._segments:
            if self._segments[key] != segment:
                raise InconsistentConnectionError(f"{key} is already connected")
            return
        stud_spec, hole_spec = self._parts[stud], self._parts[hole]
        if stud_spec.system != hole_spec.system:
            raise ValueError("connected parts must use the same brick system")
        if not segment.overlap(stud_spec, hole_spec).valid:
            raise ValueError(f"segment {segment} does not overlap for {key}")
        existing = self.relative_transform(stud, hole)
        if existing is not None:
            expected = segment.part_transform(stud_spec, hole_spec)
            if np.max(np.abs(existing - expected)) >= _TRANSFORM_TOLERANCE:
                raise InconsistentConnectionError(
                    f"segment {segment} contradicts the assembled pose of {key}"
                )
        self._segments[key] = segment
        self._neighbors[stud].add(hole)
        self._neighbors[hole].add(stud)

    def disconnect(self, key: ConnectionKey) -> None:
        del self._segments[key]
        stud, hole = key
        if (hole, stud) not in self._segments:
            self._neighbors[stud].discard(hole)
            self._neighbors[hole].discard(stud)

    def _edge_transform(self, source: int, target: int) -> np.ndarray:
        # Parallel segments between one pair are consistent by construction,
        # so any of them defines the bundle transform.
        if (source, target) in self._segments:
            return self.segment_transform((source, target))
        return inverse(self.segment_transform((target, source)))
