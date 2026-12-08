# connectivity_reveal.py
"""The reverse process of the connectivity: the all-masked start and one reveal step from time t to s, shared by the
sequential model and Topology MiDi."""

import torch

from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .connectivity_diffusion import (
    MASK,
    channel_mask,
    derive_block_state,
    mirror,
    ordinary_free,
    reveal,
    symmetrize,
    upper_mask,
)


def masked_start(batch: CoarseBatch, donors: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(state with every free pair masked, channels with every variable masked, channel variables, active ordinary
    pairs on both orientations)."""
    size, n, _ = batch.free_mask.shape
    masked = torch.full((size, n, n), MASK, dtype=torch.long, device=batch.free_mask.device)
    state = symmetrize(torch.where(batch.free_mask, masked, batch.fixed_values))
    channels, variables = batch.channels.clone(), channel_mask(batch)
    if donors:
        channels[variables] = MASK
        channels = mirror(channels, variables)
    active = ordinary_free(batch)
    return state, channels, variables, active | active.transpose(1, 2)


def reveal_connectivity(
    state: torch.Tensor,
    channels: torch.Tensor,
    logits: tuple[torch.Tensor, torch.Tensor],
    batch: CoarseBatch,
    masks: tuple,
    steps: tuple[int, int],
    log_prior: tuple[float, float],
    generator: torch.Generator | None,
    donors: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One step t -> s: the ordinary pairs drawn on the upper triangle and mirrored, then the channels and the derived
    metal-block states; the logits of a bond are lowered by the log prior (the positive-class weight of training)."""
    (ordinary_logits, channel_logits), (variables, active), (t, s) = logits, masks, steps
    n = state.shape[-1]
    ordinary_logits = ordinary_logits.clone()
    ordinary_logits[..., 1] -= log_prior[0]
    upper = upper_mask(n, state.device).unsqueeze(0)
    revealed = reveal(state, ordinary_logits, active & upper, t, s, generator)
    state = symmetrize(torch.where(active & upper, revealed, state))
    if donors:
        channel_logits = channel_logits.clone()
        channel_logits[..., 1] -= log_prior[1]
        revealed = reveal(channels, channel_logits, variables, t, s, generator)
        channels = mirror(torch.where(variables, revealed, channels), variables)
        state = torch.where(batch.metal_block_mask, derive_block_state(channels, batch.metal_block_mask), state)
    return symmetrize(torch.where(batch.free_mask, state, batch.fixed_values)), channels
