# edge.py
"""Periodic edge: atom `source` of the home cell bonded to atom `target` of the cell translated by `shift`."""

from collections.abc import Iterable
from typing import NamedTuple

Shift = tuple[int, int, int]


class PeriodicEdge(NamedTuple):
    source: int
    target: int
    shift: Shift

    @classmethod
    def of(cls, source: int, target: int, shift: Iterable[int]) -> "PeriodicEdge":
        """Edge with Python integers, from NumPy integers or integer-valued floats."""
        shift = tuple(int(component) for component in shift)
        assert len(shift) == 3
        return cls(int(source), int(target), shift)

    def reversed(self) -> "PeriodicEdge":
        """(i, j, s) and (j, i, -s) are the same undirected edge."""
        return PeriodicEdge(self.target, self.source, tuple(-component for component in self.shift))

    def canonical(self) -> "PeriodicEdge":
        """Representative with source <= target; for a self-edge, the one with the lexicographically larger shift."""
        if self.source > self.target or (self.source == self.target and self.shift < self.reversed().shift):
            return self.reversed()
        return self

    def is_zero_self_edge(self) -> bool:
        return self.source == self.target and not any(self.shift)
