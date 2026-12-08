# budget.py
"""Edge-budget batching for models on fully connected graphs (thesis, Section 'Compared Methods'): a batch keeps its
configured size unless the sum of the squared numbers of atoms would exceed the budget, in which case it is closed
early; a single structure always forms a batch. The training sampler reshuffles every epoch."""

from collections.abc import Iterable

import numpy as np
import torch


def budget_batches(
    atoms: np.ndarray | list[int], order: Iterable[int], batch_size: int, budget: int
) -> list[list[int]]:
    """The indices of `order` packed greedily into consecutive batches."""
    cost = np.asarray(atoms, np.int64) ** 2  # [N]
    batches, current, total = [], [], 0
    for index in order:
        if current and (len(current) >= batch_size or total + cost[index] > budget):
            batches.append(current)
            current, total = [], 0
        current.append(int(index))
        total += int(cost[index])
    return batches + [current] if current else batches


class BudgetBatchSampler(torch.utils.data.Sampler):
    def __init__(self, atoms: list[int], batch_size: int, budget: int, seed: int = 0) -> None:
        self.atoms, self.batch_size, self.budget, self.seed, self.epoch = atoms, batch_size, budget, seed, 0
        self.batches = self.shuffled()

    def shuffled(self) -> list[list[int]]:
        order = np.random.default_rng(self.seed + self.epoch).permutation(len(self.atoms))
        return budget_batches(self.atoms, order, self.batch_size, self.budget)

    def __iter__(self) -> Iterable[list[int]]:
        batches = self.batches
        self.epoch += 1
        self.batches = self.shuffled()
        return iter(batches)

    def __len__(self) -> int:
        return len(self.batches)
