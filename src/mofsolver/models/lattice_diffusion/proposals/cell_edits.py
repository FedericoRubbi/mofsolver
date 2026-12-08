# cell_edits.py
"""Candidate cells around the cells fitted to the Reflection Transformer's lists: every fitted cell, followed by its
jittered copies or by the Lattice DDPM's SDEdit proposals around it. Each candidate is scored on the peaks of its own
list."""

from collections.abc import Sequence

import numpy as np
import torch

from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.utils.parallel.worker_pool import WorkerPool

from ..checkpoint import DiffusionCheckpoint
from .cell_editor import CellEditor
from .cell_seed import CellSeed

MODES = ("jitter", "sdedit", "none")


class CellEdits:
    def __init__(self, mode: str, count: int, delta: float, t0: float, steps: int, batch_size: int) -> None:
        assert mode in MODES, mode
        self.mode, self.count, self.delta = mode, count, delta
        self.t0, self.steps, self.batch_size = t0, steps, batch_size

    @staticmethod
    def seeds(pool: WorkerPool, lists: ReflectionLists, structures: int, k_lists: int) -> list[tuple[int, CellSeed]]:
        """(structure, seed) of every list with a plausible fitted cell: the greedy list and k_lists samples each."""
        seeds = pool.map(CellSeed.of, lists.all_decoded(structures, k_lists), chunksize=16)
        return [(j // (k_lists + 1), seed) for j, seed in enumerate(seeds) if seed is not None]

    def candidates(self, seeded: Sequence[tuple[int, CellSeed]], structures: int, checkpoint: str) -> list[list]:
        """[(2theta, I, ('cell', G*))] per structure."""
        candidates = [[] for _ in range(structures)]
        rng = np.random.default_rng(0)
        for i, seed in seeded:
            candidates[i].append((seed.two_theta, seed.intensity, ("cell", seed.reciprocal_metric)))
            if self.mode == "jitter":
                for reciprocal in CellEditor.jittered(seed, self.count, self.delta, rng):
                    candidates[i].append((seed.two_theta, seed.intensity, ("cell", reciprocal)))
        if self.mode == "sdedit":
            device = torch.device("cuda")
            model, _ = DiffusionCheckpoint.load(checkpoint, device)
            generator = torch.Generator(device="cuda").manual_seed(0)
            for start in range(0, len(seeded), self.batch_size):
                chunk = seeded[start : start + self.batch_size]
                seeds = [seed for _, seed in chunk]
                for draw in CellEditor.sdedit(model, seeds, self.count, self.t0, self.steps, generator, device):
                    for (i, seed), reciprocal in zip(chunk, draw, strict=True):
                        candidates[i].append((seed.two_theta, seed.intensity, ("cell", reciprocal)))
        return candidates
