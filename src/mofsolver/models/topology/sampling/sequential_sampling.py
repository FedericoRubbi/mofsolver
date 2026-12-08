# sequential_sampling.py
"""Reverse process of the sequential model from the all-masked connectivity, one reveal per step."""

import torch

from mofsolver.models.linker_encoder.gathered_embeddings import GatheredEmbeddings
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from ..connectivity_reveal import masked_start, reveal_connectivity
from ..sequential_model import SequentialModel


@torch.no_grad()
def sample_connectivity(
    model: SequentialModel,
    batch: CoarseBatch,
    linker: GatheredEmbeddings,
    steps: int,
    generator: torch.Generator | None = None,
    log_prior: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (block adjacency [B, n, n] with the derived metal-block bonds, channels [B, n, n, K])."""
    donors = model.donors and batch.donors
    state, channels, variables, active = masked_start(batch, donors)
    for t in range(steps, 0, -1):
        time = torch.full((len(state),), t, device=state.device, dtype=torch.long)
        logits = model(state, channels, batch, time, linker)
        state, channels = reveal_connectivity(
            state, channels, logits, batch, (variables, active), (t, t - 1), log_prior, generator, donors
        )
    return state, channels
