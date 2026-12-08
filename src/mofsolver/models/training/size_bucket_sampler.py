# size_bucket_sampler.py
"""Endless random batches of linker types of similar size under a budget on the number of atom pairs."""

from collections.abc import Iterator, Sequence

import numpy as np

MIN_BATCH = 8


class SizeBucketSampler:
    """Types sorted by (heavy atoms, identity); a batch is a random window of that order, of size b with b N^2 <=
    pair_budget where N is the largest type among the max_batch types from the window start, shuffled."""

    def __init__(
        self,
        n_heavy: dict[str, int],
        ids: Sequence[str],
        rng: np.random.Generator,
        pair_budget: int = 300_000,
        max_batch: int = 512,
    ) -> None:
        self.order = sorted(ids, key=lambda identity: (n_heavy[identity], identity))
        self.sizes = np.asarray([n_heavy[identity] for identity in self.order])
        self.rng = rng
        self.pair_budget = pair_budget
        self.max_batch = max_batch

    def __iter__(self) -> Iterator[list[str]]:
        return self

    def __next__(self) -> list[str]:
        start = int(self.rng.integers(len(self.order)))
        largest = int(self.sizes[start : min(len(self.order), start + self.max_batch)].max())
        size = min(self.max_batch, max(MIN_BATCH, self.pair_budget // max(1, largest * largest)))
        low = max(0, start - int(self.rng.integers(size)))
        window = self.order[low : low + size]
        return [window[k] for k in self.rng.permutation(len(window))]
