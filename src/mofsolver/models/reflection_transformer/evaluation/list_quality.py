# list_quality.py
"""Precision and recall of generated reflection lists: a generated reflection is recovered when a true one lies within
0.05 degrees and, for the indexed rates, carries the same Miller indices."""

import numpy as np
import torch

from mofsolver.core.representation.reflections.reflection_tokens import decode
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.list_generation import generate
from mofsolver.models.reflection_transformer.model import ReflectionTransformer
from mofsolver.models.reflection_transformer.training.reflection_targets import targets

TOLERANCE = 0.05  # degrees


def recovered(predicted: tuple[np.ndarray, np.ndarray], true: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """[4] counts: generated near a true one, true near a generated one, and both with equal indices."""
    (predicted_hkl, predicted_two_theta), (true_hkl, true_two_theta) = predicted, true
    near = np.abs(predicted_two_theta[:, None] - true_two_theta[None, :]) <= TOLERANCE  # [n, m]
    same = near & (np.abs(predicted_hkl[:, None, :] - true_hkl[None, :, :]).sum(2) == 0)
    return np.array([near.any(1).sum(), near.any(0).sum(), same.any(1).sum(), same.any(0).sum()], dtype=np.float64)


@torch.no_grad()
def list_quality(
    model: ReflectionTransformer,
    split: PatternSplit,
    table: LinkerTable,
    autocast: dict,
    count: int | None = None,
    batch_size: int = 128,
) -> dict:
    """Greedy lists of the first `count` structures (None: all) against their observable reflections."""
    count = len(split) if count is None else min(count, len(split))
    totals, generated, true = np.zeros(4), 0, 0
    for start in range(0, count, batch_size):
        indices = torch.arange(start, min(start + batch_size, count), device=split.profiles.device)
        tokens, lengths = generate(
            model, split.batch(indices, with_sticks=False), table, model.config.max_refl, autocast=autocast
        )
        positions, intensities, hkl = split.sticks(indices)
        true_tokens, true_lengths = targets(positions, intensities, hkl.long(), split.counts[indices])
        tokens, lengths = tokens.cpu().numpy(), lengths.cpu().numpy()
        true_tokens, true_lengths = true_tokens.cpu().numpy(), true_lengths.cpu().numpy()
        for row in range(len(indices)):
            predicted_hkl, predicted_two_theta, _ = decode(tokens[row], int(lengths[row]))
            true_hkl, true_two_theta, _ = decode(true_tokens[row], int(true_lengths[row]))
            generated, true = generated + len(predicted_two_theta), true + len(true_two_theta)
            if len(predicted_two_theta) and len(true_two_theta):
                totals += recovered((predicted_hkl, predicted_two_theta), (true_hkl, true_two_theta))

    def percent(numerator: float, denominator: int) -> float:
        return float(numerator / denominator * 100) if denominator else 0.0

    precision_tt, recall_tt, precision_hkl, recall_hkl = totals
    return {
        "list_prec_tt": percent(precision_tt, generated),
        "list_rec_tt": percent(recall_tt, true),
        "list_prec_hkl": percent(precision_hkl, generated),
        "list_rec_hkl": percent(recall_hkl, true),
        "n_gen_total": int(generated),
        "n_true_total": int(true),
    }
