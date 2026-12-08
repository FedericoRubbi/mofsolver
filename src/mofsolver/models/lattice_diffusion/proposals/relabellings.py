# relabellings.py
"""The Indexing MDLM as a re-labeller of the Reflection Transformer's lists: labels consistent with the fitted cell are
kept, the others masked and resampled. Each labelling is scored on the peaks of its own list."""

import numpy as np
import torch

from mofsolver.core.representation.reflections.label_classes import MASK
from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS
from mofsolver.models.training.precision import BF16
from mofsolver.utils.parallel.worker_pool import WorkerPool

from ..indexing_mdlm import IndexingMDLM
from ..peak_batch import PeakBatch
from .relabelling_start import RelabellingStart


class Relabellings:
    def __init__(self, model: IndexingMDLM, steps: int, temperature: float, batch_size: int) -> None:
        self.model, self.steps, self.temperature, self.batch_size = model, steps, temperature, batch_size

    @staticmethod
    def starts(
        pool: WorkerPool, lists: ReflectionLists, structures: int, k_lists: int, extra_mask: float
    ) -> list[tuple[int, RelabellingStart | None]]:
        """(structure, start) of every list; list p of structure i (p = 0: the greedy list) is masked further with
        the seed 1000 i + p."""
        per_structure = k_lists + 1
        decoded = lists.all_decoded(structures, k_lists)
        seeds = [1000 * i + p for i in range(structures) for p in range(per_structure)]
        jobs = [(*one, extra_mask, seed) for one, seed in zip(decoded, seeds, strict=True)]
        starts = pool.map(RelabellingStart.of, jobs, chunksize=16)
        return [(j // per_structure, start) for j, start in enumerate(starts)]

    def labellings(self, starts: list[RelabellingStart], generator: torch.Generator) -> list[tuple]:
        """One labelling per start, its masked labels resampled (one batch)."""
        device = torch.device("cuda")
        batch = PeakBatch.from_lists([s.two_theta for s in starts], [s.intensity for s in starts], device)
        initial = torch.full((len(starts), MAX_REFLECTIONS, 3), MASK, dtype=torch.long, device=device)
        for row, start in enumerate(starts):
            initial[row, : len(start.labels)] = torch.as_tensor(start.labels, device=device)
        with torch.no_grad(), torch.autocast(**BF16):
            return self.model.labellings(batch, self.steps, generator, self.temperature, initial)

    def candidates(
        self, indexed: list[tuple[int, RelabellingStart | None]], structures: int
    ) -> tuple[list[list], float]:
        """([(2theta, I, labelling)] per structure, mean fraction of peaks with a masked label)."""
        generator = torch.Generator(device="cuda").manual_seed(0)
        candidates, masked_fractions = [[] for _ in range(structures)], []
        for first in range(0, len(indexed), self.batch_size):
            chunk = [(i, start) for i, start in indexed[first : first + self.batch_size] if start is not None]
            if not chunk:
                continue
            masked_fractions += [float((start.labels == MASK).any(1).mean()) for _, start in chunk]
            labellings = self.labellings([start for _, start in chunk], generator)
            for (i, start), labelling in zip(chunk, labellings, strict=True):
                candidates[i].append((start.two_theta, start.intensity, labelling))
        return candidates, float(np.mean(masked_fractions))
