# component.py
"""Connected component of a quotient graph with the lattice of its cycle voltages."""

from typing import NamedTuple


class PeriodicComponent(NamedTuple):
    nodes: list[int]  # increasing node indices
    rank: int  # periodic dimension: 0 molecule, 1 chain, 2 layer, 3 framework
    index: int | None  # [Z^3 : voltage lattice] for rank 3; > 1 means interpenetrated copies

    @property
    def size(self) -> int:
        return len(self.nodes)
