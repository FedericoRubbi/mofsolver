# probe.py
"""Indexing quality on held-out structures during training."""

import numpy as np
import torch

from mofsolver.evaluation.metrics.lattice.candidate_scoring import CandidateScoring
from mofsolver.evaluation.metrics.lattice.list_summary import summarise_candidates
from mofsolver.models.lattice_diffusion.proposal_model import ProposalModel
from mofsolver.utils.parallel.worker_pool import WorkerPool

from .index_split import IndexSplit
from .training_batches import TrainingBatches

BATCH = 128
SEED = 1234


class DiffusionProbe:
    """K proposals per true peak list (seeded sampling), indexed and refined by the scoring workers. Arm D is rated on
    the raw labels of its first proposal, arm L on the refined cell of highest figure of merit among the K."""

    def __init__(self, split: IndexSplit, indices: np.ndarray, pool: WorkerPool, count: int, arm: str) -> None:
        self.batches = TrainingBatches(split, jitter=0.0)
        self.indices = indices
        self.pool = pool
        self.count = count
        self.arm = arm

    def score(self, model: ProposalModel) -> tuple[dict, dict]:
        """(rates of the headline choice, all summaries); the model is back in training mode afterwards."""
        model.eval()
        generator = torch.Generator(device="cuda").manual_seed(SEED)
        identities, jobs = self.batches.split.ids, []
        for start in range(0, len(self.indices), BATCH):
            chunk = self.indices[start : start + BATCH]
            batch = self.batches.make(torch.as_tensor(chunk, device="cuda"))
            peaks, candidates = model.propose(batch, self.count, generator)
            for i, (two_theta, intensity), own in zip(chunk, peaks, candidates, strict=True):
                items = [(two_theta, intensity, candidate) for candidate in own]
                jobs.append((str(identities[i]), items, self.arm == "D", self.arm == "L"))
        rows = self.pool.map(CandidateScoring.evaluate, jobs, chunksize=4)
        model.train()
        summary = summarise_candidates(rows, "raw" if self.arm == "D" else "ref")
        return summary["k1" if self.arm == "D" else f"fom@{self.count}"], summary
