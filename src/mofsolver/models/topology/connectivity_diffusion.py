# connectivity_diffusion.py
"""Absorbing diffusion of the connectivity (thesis, Section 'Forward Processes, Connectivity'): every free pair and
every channel is masked with probability t / T; a metal-block pair takes the state derived from its channels (a bond
when any channel is a bond, no bond when all are known to be absent, masked otherwise)."""

import torch

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

NO_BOND, BOND, MASK = 0, 1, 2


def upper_mask(n: int, device: torch.device | None = None) -> torch.Tensor:
    return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)


def symmetrize(x: torch.Tensor) -> torch.Tensor:
    """The upper triangle of [..., n, n] mirrored onto the lower one (zero diagonal)."""
    upper = torch.triu(x, diagonal=1)
    return upper + upper.transpose(-1, -2)


def ordinary_free(batch: CoarseBatch) -> torch.Tensor:
    """[B, n, n] upper triangle of the free pairs that are not metal-block pairs."""
    n = batch.free_mask.shape[-1]
    return batch.free_mask & ~batch.metal_block_mask & upper_mask(n, batch.free_mask.device).unsqueeze(0)


def channel_mask(batch: CoarseBatch) -> torch.Tensor:
    """[B, n, n, K] the channel variables, on the metal-row orientation (i metal, j block) only."""
    metal_rows = (batch.roles == ROLE_METAL).unsqueeze(-1) & (batch.roles == ROLE_BLOCK).unsqueeze(1)
    return (batch.channels >= 0) & (batch.metal_block_mask & metal_rows).unsqueeze(-1)


def mirror(channels: torch.Tensor, variables: torch.Tensor) -> torch.Tensor:
    """The metal-row orientation (where `variables`) copied onto the transposed entries."""
    return torch.where(variables.transpose(1, 2), channels.transpose(1, 2), channels)


def derive_block_state(channels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[B, n, n] state of every pair from its channels; pairs without channels get MASK (the caller overwrites them)."""
    any_bond = (channels == 1).any(-1)
    none = ((channels == 0) | (channels < 0)).all(-1) & valid
    mask, bond = torch.full_like(any_bond, MASK, dtype=torch.long), torch.full_like(any_bond, BOND, dtype=torch.long)
    return torch.where(any_bond, bond, torch.where(none, torch.zeros_like(any_bond, dtype=torch.long), mask))


def corrupt(
    batch: CoarseBatch, time: torch.Tensor, steps: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward process at time t [B]: (states [B, n, n], channels [B, n, n, K]), both stored symmetrically."""
    adjacency = batch.adjacency
    size, n, _ = adjacency.shape
    rate = (time.float() / steps).view(size, 1, 1)
    keep = torch.rand((size, n, n), device=adjacency.device, generator=generator) >= rate
    state = adjacency.clone()
    state[ordinary_free(batch) & ~keep] = MASK
    state = symmetrize(state)
    channels = batch.channels
    if not (batch.donors and channels.shape[-1] > 0 and batch.metal_block_mask.any()):
        return state, channels.clone()
    variables = channel_mask(batch)
    keep_channels = torch.rand(channels.shape, device=channels.device, generator=generator) >= rate.unsqueeze(-1)
    noisy = channels.clone()
    noisy[variables & ~keep_channels] = MASK
    noisy = mirror(noisy, variables)
    derived = derive_block_state(noisy, batch.metal_block_mask)
    return torch.where(batch.metal_block_mask, derived, state), noisy


@torch.no_grad()
def reveal(
    current: torch.Tensor,
    logits: torch.Tensor,
    active: torch.Tensor,
    t: int,
    s: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Masked variables (where `active`) revealed with probability (t - s) / t, drawing the class from logits[...,
    :2]."""
    masked = (current == MASK) & active
    take = masked & (torch.rand(current.shape, device=current.device, generator=generator) < (t - s) / t)
    draw = torch.multinomial(logits.softmax(-1).reshape(-1, 2), 1, generator=generator).reshape(current.shape)
    out = current.clone()
    out[take] = draw[take]
    return out
