# teacher_forced.py
"""Teacher-forced loss and per-column accuracy of a split (clean profiles and the structures' own lists)."""

import torch

from mofsolver.core.representation.reflections.reflection_tokens import FIELDS
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.model import ReflectionTransformer
from mofsolver.models.training.precision import BF16

from .sequence_loss import column_accuracy, sequence_loss
from .training_pair import training_pair


@torch.no_grad()
def teacher_forced(
    model: ReflectionTransformer, split: PatternSplit, table: LinkerTable, batch_size: int
) -> dict[str, float]:
    """Averages over the structures of the split; the model is left in evaluation mode."""
    model.eval()
    total, loss_sum, accuracy = 0, 0.0, {}
    for start in range(0, len(split), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(split)), device=split.profiles.device)
        batch = split.batch(indices)
        batch.profile, tokens, counts, _ = training_pair(batch, 0.0, training=False)
        positions = int(counts.max().item()) * len(FIELDS) + 1
        with torch.autocast(**BF16):
            logits, _ = model(batch, table, tokens, positions, training=False)
        logits = [x.float() for x in logits]
        loss, _ = sequence_loss(logits, tokens, counts, model.config.max_refl)
        loss_sum += loss.item() * len(indices)
        for key, value in column_accuracy(logits, tokens, counts).items():
            accuracy[key] = accuracy.get(key, 0.0) + value * len(indices)
        total += len(indices)
    return {"loss": loss_sum / total} | {key: value / total for key, value in accuracy.items()}
