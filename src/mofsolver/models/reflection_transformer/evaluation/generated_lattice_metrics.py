# generated_lattice_metrics.py
"""Lattice accuracy of generated lists: the greedy list of every pattern, and optionally K samples reranked by the
agreement of their rendered profile with the observed one (rr_) and the best sample by true error (or_, an oracle that
separates generation quality from the reranking)."""

import numpy as np
import torch

from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.list_generation import generate, profile_residual, render_tokens
from mofsolver.models.reflection_transformer.model import ReflectionTransformer

from .lattice_accuracy import cells_from_tokens, lattice_metrics


def sampled_cells(
    model: ReflectionTransformer, batch: object, table: LinkerTable, samples: int, options: dict
) -> tuple[np.ndarray, np.ndarray]:
    """(cells [K, B, 6], profile residuals [K, B]) of K sampled lists per pattern."""
    cells, residuals = [], []
    for _ in range(samples):
        tokens, counts = generate(model, batch, table, model.config.max_refl, greedy=False, **options)
        cells.append(cells_from_tokens(tokens, counts)[0])
        residuals.append(profile_residual(render_tokens(tokens, counts), batch.profile).detach().cpu().numpy())
    return np.stack(cells), np.stack(residuals)


@torch.no_grad()
def generated_lattice_metrics(
    model: ReflectionTransformer,
    split: PatternSplit,
    table: LinkerTable,
    count: int | None = None,
    batch_size: int = 128,
    autocast: dict | None = None,
    samples: int = 0,
    temperature: float = 1.0,
    top_k: int = 0,
    predictions: bool = False,
) -> dict:
    """Over the first `count` structures of the split (None: all); with `predictions`, also the predicted cells
    (_pred, _pred_rr) and list lengths (_n_refl)."""
    count = len(split) if count is None else min(count, len(split))
    true = split.cells[:count].detach().cpu().numpy()
    cells, fitted, lengths, reranked, oracle = [], 0, [], [], []
    for start in range(0, count, batch_size):
        indices = torch.arange(start, min(start + batch_size, count), device=split.profiles.device)
        batch = split.batch(indices, with_sticks=False)
        tokens, list_lengths = generate(model, batch, table, model.config.max_refl, greedy=True, autocast=autocast)
        greedy_cells, infos = cells_from_tokens(tokens, list_lengths)
        cells.append(greedy_cells)
        fitted += sum(int(info["ok"]) for info in infos)
        lengths.append(list_lengths.detach().cpu().numpy())
        if samples:
            options = {"temperature": temperature, "top_k": top_k, "autocast": autocast}
            candidates, residuals = sampled_cells(model, batch, table, samples, options)
            column = np.arange(candidates.shape[1])
            reranked.append(candidates[residuals.argmin(0), column])
            target = true[start : start + len(column)]
            error = np.abs(candidates - target[None])  # [K, B, 6]
            score = (error[:, :, :3] / np.maximum(target[None, :, :3], 1e-6)).mean(2) + error[:, :, 3:].mean(2) / 90.0
            oracle.append(candidates[score.argmin(0), column])
    predicted, lengths = np.concatenate(cells), np.concatenate(lengths)
    out = lattice_metrics(predicted, true)
    out.update(fit_rate=float(fitted / count * 100), n_refl_gen=float(lengths.mean()), n=int(count))
    if samples:
        out.update(lattice_metrics(np.concatenate(reranked), true, "rr_"))
        out.update(lattice_metrics(np.concatenate(oracle), true, "or_"))
        out["rr_k"] = samples
    if predictions:
        out.update(_pred=predicted, _n_refl=lengths)
        if samples:
            out["_pred_rr"] = np.concatenate(reranked)
    return out
