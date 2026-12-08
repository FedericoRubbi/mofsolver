# connectivity_loss.py
"""Connectivity loss of the sequential model: per structure the minimum, over the legal relabellings consistent with the
revealed pairs, of the masked ordinary pairs, the auxiliary block-level pairs (metal-block, weight w_aux) and the
channels (minimum over the automorphisms of every block)."""

import numpy as np
import torch

from mofsolver.core.representation.coarse.relabelling import legal_permutations
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.models.topology.connectivity_diffusion import MASK, upper_mask
from mofsolver.models.topology.data.coarse_batch import CoarseBatch

from .relabelled_loss import automorphism_pack, channel_chunk_cost, chunk_size, masked_pair_cost, padded_automorphisms


def channel_cost(
    row: dict,
    b: int,
    batch: CoarseBatch,
    logits: torch.Tensor,
    noisy: torch.Tensor,
    q: torch.Tensor,
    model: object,
    automorphisms: dict,
) -> tuple:
    """(cost [P], consistent [P], masked channels) of the channels of structure b under every relabelling q [P, n]."""
    n, device = len(row["z"]), q.device
    metals = torch.as_tensor(np.where(row["role"] == ROLE_METAL)[0], device=device, dtype=torch.long)
    blocks_np, sigma_np, valid_np = automorphism_pack(row, automorphisms)
    blocks = torch.as_tensor(blocks_np, device=device, dtype=torch.long)
    clean, noisy = batch.channels[b, :n, :n], noisy[b, :n, :n][metals][:, blocks]  # [n, n, K], [M, L, K]
    sigma, valid = padded_automorphisms(sigma_np, valid_np, clean.shape[-1], device)
    log_probabilities = torch.log_softmax(logits[b, :n, :n][metals][:, blocks], -1)  # [M, L, K, 2]
    scores = (-log_probabilities[..., 0], -log_probabilities[..., 1])
    costs, consistent = [], []
    per = chunk_size(len(q), len(metals), sigma.shape[1], clean.shape[-1])
    for first in range(0, len(blocks), per):
        part = slice(first, min(len(blocks), first + per))
        relabelled = (q[:, metals], q[:, blocks][:, part])
        cost, ok = channel_chunk_cost(
            clean, relabelled, sigma[part], (scores[0][:, part], scores[1][:, part]), noisy[:, part], model.w_chan
        )
        ok = ok & valid[None, part, :]
        costs.append(cost.masked_fill(~ok, float("inf")).min(2).values)
        consistent.append(ok.any(2))
    cost, consistent = torch.cat(costs, 1), torch.cat(consistent, 1)  # [P, L]
    return (
        torch.where(consistent, cost, torch.zeros_like(cost)).sum(1) / len(blocks),
        consistent.all(1),
        int((noisy == MASK).sum()),
    )


def connectivity_loss(
    ordinary_logits: torch.Tensor,
    channel_logits: torch.Tensor,
    batch: CoarseBatch,
    state: torch.Tensor,
    noisy_channels: torch.Tensor,
    model: object,
    automorphisms: dict,
    auxiliary_weight: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    donors = model.donors and batch.donors
    device, totals = ordinary_logits.device, []
    diagnostics = {key: [] for key in ("edge", "aux", "chan", "pos_ce", "neg_ce", "cand")}
    diagnostics |= {"non_identity": 0, "fallback": 0, "masked_ord": 0, "masked_chan": 0}
    for b, row in enumerate(batch.rows):
        n = len(row["z"])
        st, free, mb = state[b, :n, :n], batch.free_mask[b, :n, :n], batch.metal_block_mask[b, :n, :n]
        upper = upper_mask(n, device)
        ordinary_masked, ordinary_revealed = (st == MASK) & free & ~mb & upper, (st != MASK) & free & ~mb & upper
        auxiliary_masked = (st == MASK) & mb & upper
        q = torch.as_tensor(np.stack(legal_permutations(row)[0]), device=device, dtype=torch.long)  # [P, n]
        aligned = batch.adjacency[b, :n, :n][q[:, :, None], q[:, None, :]]  # [P, n, n]
        valid = (
            (aligned[:, ordinary_revealed] == st[ordinary_revealed]).all(1)
            if ordinary_revealed.any()
            else torch.ones(len(q), dtype=torch.bool, device=device)
        )
        zero = ordinary_logits[b].sum() * 0 + channel_logits[b].sum() * 0
        log_probabilities = torch.log_softmax(ordinary_logits[b, :n, :n], -1)
        edge, labels, nll = zero.expand(len(q)), None, None
        if ordinary_masked.any():
            edge, labels, nll = masked_pair_cost(log_probabilities, aligned, ordinary_masked, model.w_ord)
            diagnostics["masked_ord"] += int(ordinary_masked.sum())
        auxiliary = zero.expand(len(q))
        if donors and auxiliary_masked.any():
            auxiliary = masked_pair_cost(log_probabilities, aligned, auxiliary_masked, model.w_mb)[0]
        channels = zero.expand(len(q))
        if donors and (row["role"] == ROLE_METAL).any() and (row["role"] == ROLE_BLOCK).any():
            channels, consistent, masked = channel_cost(
                row, b, batch, channel_logits, noisy_channels, q, model, automorphisms
            )
            valid = valid & consistent
            diagnostics["masked_chan"] += masked
        total = (edge + auxiliary_weight * auxiliary + channels).masked_fill(~valid, float("inf"))
        choice = int(total.detach().argmin())
        if not torch.isfinite(total[choice]):
            choice, total = 0, edge + auxiliary_weight * auxiliary + channels
            diagnostics["fallback"] += 1
        totals.append(total[choice] if torch.isfinite(total[choice]) else zero)
        for key, value in (("edge", edge), ("aux", auxiliary), ("chan", channels)):
            diagnostics[key].append(float(value[choice]))
        diagnostics["cand"].append(len(q))
        diagnostics["non_identity"] += int(choice != 0)
        if labels is not None:
            chosen, entropy = labels[choice], nll[choice].detach()
            if (chosen == 1).any():
                diagnostics["pos_ce"].append(float(entropy[chosen == 1].mean()))
            if (chosen == 0).any():
                diagnostics["neg_ce"].append(float(entropy[chosen == 0].mean()))
    return torch.stack(totals).mean(), summary(diagnostics)


def summary(diagnostics: dict) -> dict:
    def mean(key: str) -> float:
        return float(np.mean(diagnostics[key])) if diagnostics[key] else float("nan")

    info = {key: float(np.mean(diagnostics[key])) for key in ("edge", "aux", "chan")}
    info |= {"positive_ce": mean("pos_ce"), "negative_ce": mean("neg_ce"), "masked_ord": diagnostics["masked_ord"]}
    info |= {"masked_chan": diagnostics["masked_chan"], "mean_candidates": float(np.mean(diagnostics["cand"]))}
    return info | {"non_identity_choice": diagnostics["non_identity"], "fallback_identity": diagnostics["fallback"]}
