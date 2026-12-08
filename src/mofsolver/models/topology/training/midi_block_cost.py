# midi_block_cost.py
"""Cost of the blocks of a structure in the joint loss: for every relabelling and every block, the minimum over the
automorphisms of its candidates of the channel cost (divided by the number of blocks) plus lam times the coordinate
cost of its centroid and donor points (divided by 3 N)."""

import numpy as np
import torch

from mofsolver.core.representation.coarse.roles import ROLE_METAL
from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.nn.wrapped_normal import d_log_wrapped_normal
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .relabelled_loss import automorphism_pack, channel_chunk_cost, chunk_size, padded_automorphisms


def donor_point_error(own: torch.Tensor, sources: torch.Tensor, points: tuple, schedule: SigmaSchedule) -> torch.Tensor:
    """[P, b, S] squared error of the score at the donor points own [b, K] of a chunk when slot (block, k) takes the
    donor sigma(k) of the relabelled block, sources [P, b, S, K] (point indices, -1 for none)."""
    noisy, clean, score, time = points
    present = (own >= 0)[None, :, None, :] & (sources >= 0)
    own = own.clamp(min=0)
    difference = noisy[own][None, :, None] - clean[sources.clamp(min=0)]  # [P, b, S, K, 3]
    target = d_log_wrapped_normal(difference, schedule.sigmas[time]) / schedule.sigmas_norm[time].sqrt()
    return (((score[own][None, :, None] - target) ** 2).sum(-1) * present.float()).sum(-1)


def block_cost(
    row: dict,
    b: int,
    batch: CoarseBatch,
    channel_logits: torch.Tensor,
    noisy_channels: torch.Tensor,
    q: torch.Tensor,
    points: tuple,
    schedule: SigmaSchedule,
    model: object,
    lam: float,
    point_count: int,
    automorphisms: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(block cost [P], their coordinate part [P], consistent [P]); points = (noisy, clean, score, time) of the
    structure."""
    n, device = len(row["z"]), q.device
    noisy, clean, score, time = points
    blocks_np, sigma_np, valid_np = automorphism_pack(row, automorphisms)
    blocks = torch.as_tensor(blocks_np, device=device, dtype=torch.long)
    clean_channels = batch.channels[b, :n, :n]
    automorphism_count, width = sigma_np.shape[1], clean_channels.shape[-1]
    sigma, valid = padded_automorphisms(sigma_np, valid_np, width, device)
    donor_points = batch.donor_index[b]  # [n, K] point index or -1
    metals = torch.as_tensor(np.where(row["role"] == ROLE_METAL)[0], device=device, dtype=torch.long)
    relabelled_blocks = q[:, blocks]
    target = schedule.score_target(
        noisy[blocks].unsqueeze(0).expand(len(q), -1, -1), clean[relabelled_blocks], time.expand(len(q))
    )
    centroid = ((score[blocks].unsqueeze(0) - target) ** 2).sum(-1)  # [P, L]
    if len(metals):
        log_probabilities = torch.log_softmax(channel_logits[b, :n, :n][metals][:, blocks], -1)
        scores = (-log_probabilities[..., 0], -log_probabilities[..., 1])
        noisy_mb = noisy_channels[b, :n, :n][metals][:, blocks]
    totals, coordinates, consistent = [], [], []
    per = chunk_size(len(q), len(metals), automorphism_count, width)
    for first in range(0, len(blocks), per):
        part = slice(first, min(len(blocks), first + per))
        chunk_sigma = sigma[part]  # [b, S, K]
        sources = donor_points[relabelled_blocks[:, part, None, None], chunk_sigma[None]]  # [P, b, S, K]
        coordinate = centroid[:, part, None] + donor_point_error(donor_points[blocks][part], sources, points, schedule)
        ok = valid[None, part, :].expand(len(q), -1, -1)
        if len(metals):
            relabelled = (q[:, metals], relabelled_blocks[:, part])
            channels, channels_ok = channel_chunk_cost(
                clean_channels,
                relabelled,
                chunk_sigma,
                (scores[0][:, part], scores[1][:, part]),
                noisy_mb[:, part],
                model.w_chan,
            )
            ok = ok & channels_ok
        else:
            channels = torch.zeros_like(coordinate)
        total = (channels / len(blocks) + lam * coordinate / (3 * point_count)).masked_fill(~ok, float("inf"))
        best = total.min(2)
        totals.append(best.values)
        consistent.append(ok.any(2))
        coordinates.append(coordinate.gather(2, best.indices.unsqueeze(-1)).squeeze(-1))
    totals, consistent, coordinates = torch.cat(totals, 1), torch.cat(consistent, 1), torch.cat(coordinates, 1)
    zeros = torch.zeros_like(totals)
    return (
        torch.where(consistent, totals, zeros).sum(1),
        torch.where(consistent, coordinates, zeros).sum(1),
        consistent.all(1),
    )
