# relabelled_loss.py
"""Pieces of the connectivity losses, which take the minimum over the legal relabellings of a structure and, per
block, over the automorphisms of its candidate donors: class-weighted cross entropies of the masked ordinary pairs and
of the channels of a chunk of blocks under every relabelling."""

import numpy as np
import torch

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.models.topology.connectivity_diffusion import MASK

CHUNK_ELEMENTS = 30_000_000  # elements of the [relabellings, metals, blocks, automorphisms, K] channel tensor at once


def weighted_cross_entropy(
    nll: torch.Tensor, labels: torch.Tensor, positive_weight: float, mask: torch.Tensor
) -> tuple:
    """(class-weighted mean of nll over the last axis, whether any entry counted)."""
    weights = torch.where(labels == 1, torch.full_like(nll, positive_weight), torch.ones_like(nll)) * mask
    return (nll * weights).sum(-1) / weights.sum(-1).clamp(min=1e-9), weights.sum(-1) > 0


def masked_pair_cost(
    log_probabilities: torch.Tensor, aligned: torch.Tensor, masked: torch.Tensor, positive_weight: float
) -> tuple:
    """(cost [P], labels [P, M], nll [P, M]) of the masked pairs under the relabelled adjacencies aligned [P, n, n]."""
    count = len(aligned)
    labels = aligned[:, masked]
    nll = -log_probabilities[masked].unsqueeze(0).expand(count, -1, -1).gather(2, labels.unsqueeze(-1)).squeeze(-1)
    return weighted_cross_entropy(nll, labels, positive_weight, torch.ones_like(nll))[0], labels, nll


def automorphism_pack(row: dict, automorphisms: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(blocks [L], automorphisms of their candidates [L, S, K] padded with the identity, valid [L, S]), cached on the
    row."""
    if "_aut_pack" in row:
        return row["_aut_pack"]
    blocks = np.where(row["role"] == ROLE_BLOCK)[0]
    lists = [np.asarray(automorphisms[row["block_id"][b]], np.int64) for b in blocks]
    count, width = max(len(a) for a in lists), max(a.shape[1] for a in lists)
    sigma = np.tile(np.arange(width), (len(blocks), count, 1))
    valid = np.zeros((len(blocks), count), bool)
    for i, a in enumerate(lists):
        sigma[i, : len(a), : a.shape[1]] = a
        valid[i, : len(a)] = True
    row["_aut_pack"] = (blocks, sigma, valid)
    return row["_aut_pack"]


def padded_automorphisms(sigma: np.ndarray, valid: np.ndarray, width: int, device: torch.device) -> tuple:
    """The packed automorphisms extended with the identity to the channel width of the batch."""
    sigma, valid = torch.as_tensor(sigma, device=device, dtype=torch.long), torch.as_tensor(valid, device=device)
    count, padded = sigma.shape[1], sigma.shape[2]
    if padded < width:
        extension = torch.arange(padded, width, device=device).view(1, 1, -1).expand(sigma.shape[0], count, -1)
        sigma = torch.cat([sigma, extension], -1)
    return sigma[..., :width], valid


def chunk_size(relabellings: int, metals: int, automorphisms: int, width: int) -> int:
    return max(1, CHUNK_ELEMENTS // max(1, relabellings * max(1, metals) * automorphisms * width))


def channel_chunk_cost(
    clean: torch.Tensor, relabelled: tuple, sigma: torch.Tensor, scores: tuple, noisy: torch.Tensor, weight: float
) -> tuple:
    """(cost [P, b, S], consistent [P, b, S]) of the channels of a chunk of b blocks for every relabelling P and
    automorphism S: weighted cross entropy over the metals and ranks of the masked channels; consistent where the
    revealed channels agree. clean [n, n, K]; relabelled (metals [P, M], blocks [P, b]); sigma [b, S, K]; scores
    (nll of 0, nll of 1) [M, b, K]; noisy [M, b, K]."""
    metals, blocks = relabelled
    labels = clean[
        metals[:, :, None, None, None], blocks[:, None, :, None, None], sigma[None, None, :, :, :]
    ]  # [P, M, b, S, K]
    nll = torch.where(labels == 1, scores[1][None, :, :, None, :], scores[0][None, :, :, None, :])
    masked = (noisy == MASK)[None, :, :, None, :].float()
    weights = torch.where(labels == 1, torch.full_like(nll, weight), torch.ones_like(nll)) * masked
    cost = (nll * weights).sum((1, 4)) / weights.sum((1, 4)).clamp(min=1e-9)
    revealed = ((noisy == 0) | (noisy == 1))[None, :, :, None, :]
    return cost, ((labels == noisy[None, :, :, None, :]) | ~revealed).all(4).all(1)
