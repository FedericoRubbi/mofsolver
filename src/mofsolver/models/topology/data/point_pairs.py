# point_pairs.py
"""Pair inputs of Topology MiDi over the coarse nodes and the donor points."""

import torch
import torch.nn.functional as F
from torch import nn

from mofsolver.core.representation.coarse.roles import RELATION_CLASSES, ROLE_METAL
from mofsolver.models.topology.denoiser_inputs import PAIR_INPUTS

from .coarse_batch import CoarseBatch

POINT_PAIR_INPUTS = 1 + 1 + 3 + 1 + 1 + 8  # coarse pair, channel pair, channel state, member, same block, relation


def point_pairs(
    coarse: torch.Tensor, channels: torch.Tensor, batch: CoarseBatch, relation_embedding: nn.Embedding
) -> torch.Tensor:
    """Pair inputs [B, N, N, .]: coarse pairs, a coarse flag, the channel of (metal, donor point), membership of a
    donor point in a block, and the relation class of two donor points of the same block."""
    size, n = batch.roles.shape
    s, device = batch.donor_blocks.shape[1], batch.roles.device
    rows, nodes = torch.arange(size, device=device).unsqueeze(1), torch.arange(n, device=device).view(1, n, 1)
    block, rank, donor = batch.donor_blocks.clamp(min=0), batch.donor_ranks.clamp(min=0), batch.donor_mask
    E = torch.zeros((size, n + s, n + s, PAIR_INPUTS + POINT_PAIR_INPUTS), device=device)  # noqa: N806
    E[:, :n, :n, :PAIR_INPUTS] = coarse
    E[:, :n, :n, PAIR_INPUTS] = (batch.node_mask.unsqueeze(1) & batch.node_mask.unsqueeze(2)).float()
    state = channels[rows.unsqueeze(2), nodes, block.unsqueeze(1), rank.unsqueeze(1)]  # [B, n, s]
    is_channel = (state >= 0) & (batch.roles == ROLE_METAL).unsqueeze(-1) & donor.unsqueeze(1)
    channel = torch.cat(
        (
            is_channel.unsqueeze(-1).float(),
            F.one_hot(state.clamp(min=0), 3).float() * is_channel.unsqueeze(-1).float(),
        ),
        -1,
    )
    E[:, :n, n:, PAIR_INPUTS + 1 : PAIR_INPUTS + 5], E[:, n:, :n, PAIR_INPUTS + 1 : PAIR_INPUTS + 5] = (
        channel,
        channel.transpose(1, 2),
    )
    member = (batch.donor_blocks.unsqueeze(1) == nodes) & donor.unsqueeze(1)  # [B, n, s]
    E[:, :n, n:, PAIR_INPUTS + 5], E[:, n:, :n, PAIR_INPUTS + 5] = member.float(), member.transpose(1, 2).float()
    same = (
        (batch.donor_blocks.unsqueeze(2) == batch.donor_blocks.unsqueeze(1)) & donor.unsqueeze(2) & donor.unsqueeze(1)
    )
    same = same & ~torch.eye(s, dtype=torch.bool, device=device)
    relations = batch.candidate_relations[rows.unsqueeze(2), block.unsqueeze(2), rank.unsqueeze(2), rank.unsqueeze(1)]
    E[:, n:, n:, PAIR_INPUTS + 6] = same.float()
    E[:, n:, n:, PAIR_INPUTS + 7 :] = (
        relation_embedding(relations.clamp(max=RELATION_CLASSES - 1)) * same.unsqueeze(-1).float()
    )
    return E
