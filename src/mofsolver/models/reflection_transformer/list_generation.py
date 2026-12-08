# list_generation.py
"""Autoregressive generation of reflection lists, greedy or sampled, with cached keys and values; a generated list
rendered back into a profile, for reranking samples by their agreement with the observed pattern."""

import numpy as np
import torch

from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MIN
from mofsolver.core.diffraction.profile_rendering import render
from mofsolver.core.representation.reflections.reflection_bins import (
    FINE_BINS,
    INTENSITY_LEVELS,
    MIN_INTENSITY,
    TWO_THETA_BIN,
)
from mofsolver.core.representation.reflections.reflection_tokens import (
    COLUMNS,
    FIELD_COLUMNS,
    FIELDS,
    MAX_REFLECTIONS,
    STOP,
)
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_batch import PatternBatch

from .model import ReflectionTransformer

NO_AUTOCAST = {"device_type": "cuda", "enabled": False}


def pick(logits: torch.Tensor, greedy: bool, temperature: float, top_k: int) -> torch.Tensor:
    """One class per row of logits [B, classes]: the argmax, or a draw at the temperature among the top_k (0: all)."""
    if greedy:
        return logits.argmax(-1)
    scaled = logits / max(temperature, 1e-6)
    if top_k:
        threshold = scaled.topk(min(top_k, scaled.shape[-1]), -1).values[:, -1:]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
    return torch.multinomial(torch.softmax(scaled, -1), 1)[:, 0]


@torch.no_grad()
def generate(
    model: ReflectionTransformer,
    batch: PatternBatch,
    table: LinkerTable,
    max_reflections: int = MAX_REFLECTIONS,
    greedy: bool = True,
    temperature: float = 1.0,
    top_k: int = 0,
    autocast: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (tokens [B, R, 6] int64, counts [B]); a list ends when its h column draws STOP."""
    model.eval()
    autocast = autocast or NO_AUTOCAST
    device, size = batch.profile.device, len(batch.profile)
    with torch.autocast(**autocast):
        memory = model.encode(batch, table, training=False)
    caches = [{} for _ in model.decoder.layers]
    tokens = torch.zeros(size, max_reflections, COLUMNS, dtype=torch.long, device=device)
    counts = torch.zeros(size, dtype=torch.long, device=device)
    done = torch.zeros(size, dtype=torch.bool, device=device)
    record = torch.zeros(size, COLUMNS, dtype=torch.long, device=device)  # the record being generated
    for position in range(max_reflections * len(FIELDS) + 1):
        field, index = position % len(FIELDS), position // len(FIELDS)  # the field this position predicts
        if index >= max_reflections:
            break
        with torch.autocast(**autocast):
            logits = model.decoder.step(model.decoder.embed_position(record, position), memory, caches)
        for j, column in enumerate(FIELD_COLUMNS[field]):
            chosen = pick(logits[column][:, 0].float(), greedy, temperature, top_k)
            if field == 0 and j == 0:
                stop = chosen == STOP
                done = done | stop
                chosen = torch.where(stop, torch.zeros_like(chosen), chosen)
            record[:, column] = torch.where(done, torch.zeros_like(chosen), chosen)
        if field == len(FIELDS) - 1:  # the record is complete
            live = ~done
            tokens[:, index] = torch.where(live[:, None], record, torch.zeros_like(record))
            counts = counts + live.long()
            if done.all():
                break
    return tokens, counts


def render_tokens(tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """The profile [B, 1351] of generated lists, from positions and intensities computed in float32."""
    live = torch.arange(tokens.shape[1], device=tokens.device)[None, :] < counts[:, None]
    positions = TWO_THETA_MIN + (tokens[:, :, 3] * FINE_BINS + tokens[:, :, 4]).float() * TWO_THETA_BIN
    levels = tokens[:, :, 5].float() / (INTENSITY_LEVELS - 1)
    intensities = MIN_INTENSITY * torch.exp(levels * np.log(1.0 / MIN_INTENSITY))
    return render(positions * live, intensities * live, counts.to(torch.long))


def profile_residual(rendered: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference [B] of max-normalised profiles."""
    return (rendered - observed).abs().mean(1)
