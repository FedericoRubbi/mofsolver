# midi_loss.py
"""Joint loss of Topology MiDi (thesis, Equation joint_loss): the connectivity loss plus lam times the mean squared
error of the score of the coordinates, inside the choice of the relabelling; per block the channel and coordinate costs
of its centroid and donor points are minimised together over its automorphisms. When the relabellings are sampled
(above 128), the assignment that minimises the coordinate term within every group of identical nodes is added."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from mofsolver.core.representation.coarse.relabelling import legal_permutations
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.topology.connectivity_diffusion import MASK, upper_mask
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .midi_block_cost import block_cost
from .relabelled_loss import masked_pair_cost


def coordinate_assignment(
    score: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    groups: list,
    time: torch.Tensor,
    schedule: SigmaSchedule,
) -> np.ndarray:
    """q [n]: within every group, slot i takes source j minimising the separable coordinate term (Hungarian)."""
    q = np.arange(noisy.shape[0])
    with torch.no_grad():
        for group in groups:
            if len(group) < 2:
                continue
            group = np.asarray(group)
            index = torch.as_tensor(group, device=noisy.device)
            pairs = (
                noisy[index][:, None, :].expand(-1, len(group), -1),
                clean[index][None, :, :].expand(len(group), -1, -1),
            )
            target = schedule.score_target(*pairs, time.expand(len(group)))
            cost = ((score[index][:, None, :] - target) ** 2).sum(-1).cpu().numpy()
            rows, columns = linear_sum_assignment(cost)
            q[group[rows]] = group[columns]
    return q


def identical_groups(row: dict) -> list[np.ndarray]:
    role, z, ids = row["role"], row["z"], np.asarray(row["block_id"])
    groups = [np.where((role != ROLE_BLOCK) & (z == zz))[0] for zz in set(z[role != ROLE_BLOCK].tolist())]
    return groups + [np.where((role == ROLE_BLOCK) & (ids == tt))[0] for tt in set(ids[role == ROLE_BLOCK].tolist())]


def midi_loss(
    ordinary_logits: torch.Tensor,
    channel_logits: torch.Tensor,
    score: torch.Tensor,
    batch: CoarseBatch,
    state: torch.Tensor,
    noisy_channels: torch.Tensor,
    noisy_points: torch.Tensor,
    coordinate_time: torch.Tensor,
    schedule: SigmaSchedule,
    model: object,
    automorphisms: dict,
    auxiliary_weight: float = 0.2,
    lam: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    device, totals = ordinary_logits.device, []
    diagnostics = {key: [] for key in ("edge", "aux", "coord", "cand")} | {
        "non_identity": 0,
        "fallback": 0,
        "hungarian": 0,
    }
    for b, row in enumerate(batch.rows):
        n = len(row["z"])
        points = n + len(row["sub_block"])
        st, free, mb = state[b, :n, :n], batch.free_mask[b, :n, :n], batch.metal_block_mask[b, :n, :n]
        upper = upper_mask(n, device)
        ordinary_masked, ordinary_revealed = (st == MASK) & free & ~mb & upper, (st != MASK) & free & ~mb & upper
        auxiliary_masked = (st == MASK) & mb & upper
        noisy, clean, own_score, time = noisy_points[b], batch.points[b], score[b], coordinate_time[b]
        candidates, info = legal_permutations(row)
        if info.get("approximate"):
            candidates = list(candidates) + [
                coordinate_assignment(own_score[:n], noisy[:n], clean[:n], identical_groups(row), time, schedule)
            ]
            diagnostics["hungarian"] += 1
        q = torch.as_tensor(np.stack(candidates), device=device, dtype=torch.long)
        aligned = batch.adjacency[b, :n, :n][q[:, :, None], q[:, None, :]]
        valid = (
            (aligned[:, ordinary_revealed] == st[ordinary_revealed]).all(1)
            if ordinary_revealed.any()
            else torch.ones(len(q), dtype=torch.bool, device=device)
        )
        zero = ordinary_logits[b].sum() * 0 + channel_logits[b].sum() * 0 + own_score.sum() * 0
        log_probabilities = torch.log_softmax(ordinary_logits[b, :n, :n], -1)
        edge = (
            masked_pair_cost(log_probabilities, aligned, ordinary_masked, model.w_ord)[0]
            if ordinary_masked.any()
            else zero.expand(len(q))
        )
        auxiliary = (
            masked_pair_cost(log_probabilities, aligned, auxiliary_masked, model.w_mb)[0]
            if auxiliary_masked.any()
            else zero.expand(len(q))
        )
        explicit = torch.as_tensor(np.where(row["role"] != ROLE_BLOCK)[0], device=device, dtype=torch.long)
        coordinates = zero.expand(len(q))
        if len(explicit):  # explicit atoms: the coordinate cost under every relabelling
            target = schedule.score_target(
                noisy[explicit].unsqueeze(0).expand(len(q), -1, -1), clean[q[:, explicit]], time.expand(len(q))
            )
            coordinates = ((own_score[explicit].unsqueeze(0) - target) ** 2).sum((1, 2))
        blocks, block_coordinates = zero.expand(len(q)), zero.expand(len(q))
        if (row["role"] == ROLE_BLOCK).any():
            structure = (noisy, clean, own_score, time)
            blocks, block_coordinates, consistent = block_cost(
                row, b, batch, channel_logits, noisy_channels, q, structure, schedule, model, lam, points, automorphisms
            )
            valid = valid & consistent
        total = (edge + auxiliary_weight * auxiliary + blocks + lam * coordinates / (3 * points)).masked_fill(
            ~valid, float("inf")
        )
        choice = int(total.detach().argmin())
        if not torch.isfinite(total[choice]):
            choice, total = 0, edge + auxiliary_weight * auxiliary + lam * coordinates / (3 * points)
            diagnostics["fallback"] += 1
        totals.append(total[choice] if torch.isfinite(total[choice]) else zero)
        diagnostics["edge"].append(float(edge[choice]))
        diagnostics["aux"].append(float(auxiliary[choice]))
        diagnostics["coord"].append(float((coordinates[choice] + block_coordinates[choice]) / (3 * points)))
        diagnostics["cand"].append(len(q))
        diagnostics["non_identity"] += int(choice != 0)
    info = {key: float(np.mean(diagnostics[key])) for key in ("edge", "aux", "coord")} | {
        "mean_candidates": float(np.mean(diagnostics["cand"]))
    }
    info |= {
        "non_identity_choice": diagnostics["non_identity"],
        "fallback_identity": diagnostics["fallback"],
        "hungarian": diagnostics["hungarian"],
    }
    return torch.stack(totals).mean(), info
