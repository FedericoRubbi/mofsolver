# proposal_model.py
"""A diffusion model over peak lists whose samples are lattice candidates for the candidate scoring."""

import numpy as np
import torch
from torch import nn

from mofsolver.models.training.precision import BF16

from .peak_batch import PeakBatch


class ProposalModel(nn.Module):
    SAMPLING_STEPS: int

    def proposals(self, batch: PeakBatch, generator: torch.Generator | None, steps: int) -> list[tuple]:
        """One candidate per list of the batch."""
        raise NotImplementedError

    def propose(
        self, batch: PeakBatch, count: int, generator: torch.Generator | None = None, steps: int | None = None
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[list[tuple]]]:
        """count candidates per list, sampled in bf16, with the peaks they index: ([(2theta, I)], [[candidate]])."""
        peaks = batch.lists()
        candidates = [[] for _ in peaks]
        for _ in range(count):
            with torch.autocast(**BF16):
                drawn = self.proposals(batch, generator, steps or self.SAMPLING_STEPS)
            for own, candidate in zip(candidates, drawn, strict=True):
                own.append(candidate)
        return peaks, candidates
