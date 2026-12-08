# list_proposals.py
"""Candidates of the pool rows from the Reflection Transformer's lists: every list itself (the greedy one first), or
the proposals of a diffusion model from the peaks of the true reflections, of the greedy list or of every sampled
list. Each proposal is scored on the peaks of the list it was drawn from."""

from collections.abc import Sequence

import numpy as np
import torch

from mofsolver.core.representation.reflections.reflection_bins import (
    intensity_level,
    intensity_of_level,
    two_theta_bin,
    two_theta_of_bin,
)
from mofsolver.core.representation.reflections.reflection_lists import GREEDY, ReflectionLists
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable

from ..peak_batch import PeakBatch
from ..proposal_model import ProposalModel

Peaks = tuple[np.ndarray, np.ndarray]
INPUTS = ("true", "greedy", "samples")


class ListProposals:
    def __init__(self, model: ProposalModel, count: int, steps: int | None, batch_size: int) -> None:
        self.model, self.count, self.steps, self.batch_size = model, count, steps, batch_size

    @staticmethod
    def lists_as_candidates(lists: ReflectionLists, structures: int) -> list[list[tuple]]:
        """Every list of a structure as a candidate, the greedy one first (no observed peaks are needed)."""
        samples = [GREEDY, *range(lists.sample_count)]
        return [
            [(np.zeros(0), np.zeros(0), ("list", *lists.decoded(i, k))) for k in samples] for i in range(structures)
        ]

    @staticmethod
    def inputs(mode: str, lists: ReflectionLists | None, split: str, identities: Sequence[str]) -> list[list[Peaks]]:
        """The peak lists the model reads per structure: the true reflections quantised as the lists, the greedy list,
        or every sampled list."""
        assert mode in INPUTS, mode
        if mode == "true":
            TruthTable.activate(split)
            truths = [TruthTable.active.truth(identity) for identity in identities]
            return [
                [(two_theta_of_bin(two_theta_bin(t.two_theta)), intensity_of_level(intensity_level(t.intensity)))]
                for t in truths
            ]
        samples = [GREEDY] if mode == "greedy" else range(lists.sample_count)
        return [[lists.decoded(i, k)[1:] for k in samples] for i in range(len(identities))]

    def propose(
        self, inputs: list[list[Peaks]], list_index: int, generator: torch.Generator, items: list[list[tuple]]
    ) -> None:
        """Appends to items, per structure, the proposals from its input list `list_index`, in batches."""
        device = torch.device("cuda")
        for start in range(0, len(inputs), self.batch_size):
            chunk = range(start, min(start + self.batch_size, len(inputs)))
            chunk_peaks = [inputs[i][list_index] for i in chunk]
            batch = PeakBatch.from_lists([p[0] for p in chunk_peaks], [p[1] for p in chunk_peaks], device)
            peaks, candidates = self.model.propose(batch, self.count, generator, self.steps)
            for i, (two_theta, intensity), own in zip(chunk, peaks, candidates, strict=True):
                items[i] += [(two_theta, intensity, candidate) for candidate in own]
