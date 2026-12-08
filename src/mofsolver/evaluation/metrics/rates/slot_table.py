# slot_table.py
"""Per-slot results of one method and stage over a panel, with the @1, @K and per-slot rates built on them."""

from collections.abc import Callable, Sequence

from mofsolver.utils.io.result_files import ResultFiles

Slot = tuple[int, int]
MAX_ENERGY_BELOW = 1.0  # eV/atom


class SlotTable:
    """@1 is the slot with the lowest Rwp (ties: the lower slot), @K any of the K slots; a missing slot fails
    everything."""

    def __init__(
        self,
        files: ResultFiles,
        targets: Sequence[int],
        k: int,
        reference_energy: dict[int, float],
        rwp_threshold: float,
        energy_threshold: float,
    ) -> None:
        self.files, self.targets, self.k = files, list(targets), k
        self.reference_energy = reference_energy
        self.rwp_threshold, self.energy_threshold = rwp_threshold, energy_threshold
        self.scores = files.by_slot("scores")
        self.slots = [(t, j) for t in self.targets for j in range(k)]

    def value(self, slot: Slot, key: str) -> bool | int | float | str | None:
        """The stored criterion of a slot (None when the slot or the key is absent)."""
        return self.scores.get(slot, {}).get(key)

    def rwp(self, slot: Slot) -> float:
        rwp = self.value(slot, "rwp")
        return rwp if rwp is not None else 1.0

    def best_slot(self, target: int) -> int:
        """@1: the slot with the lowest Rwp, ties broken by the lower slot."""
        return min(range(self.k), key=lambda j: (self.rwp((target, j)), j))

    def at_1(self, criterion: Callable[[Slot], object]) -> float:
        return sum(bool(criterion((t, self.best_slot(t)))) for t in self.targets) / len(self.targets)

    def at_k(self, criterion: Callable[[Slot], object]) -> float:
        return sum(any(bool(criterion((t, j))) for j in range(self.k)) for t in self.targets) / len(self.targets)

    def per_slot(self, criterion: Callable[[Slot], object]) -> float:
        return sum(bool(criterion(s)) for s in self.slots) / len(self.slots)
