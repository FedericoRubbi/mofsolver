# sequence_loss.py
"""Teacher-forced cross entropy over every field of the reflection stream, plus the STOP decision; and the per-column
accuracy. Output position t predicts the token after input position t: its field is t mod 5 and its record t // 5;
position 5 n is the STOP class of the h column, everything after it is masked."""

import torch
import torch.nn.functional as F

from mofsolver.core.representation.reflections.reflection_tokens import FIELD_COLUMNS, FIELDS, STOP


def column_names() -> list[str]:
    return [
        f"{FIELDS[f]}{j if len(columns) > 1 else ''}"
        for f, columns in enumerate(FIELD_COLUMNS)
        for j in range(len(columns))
    ]


def targets_of(tokens: torch.Tensor, records: torch.Tensor, column: int, max_reflections: int) -> torch.Tensor:
    """The target [B, P] of every output position for one column."""
    index = records.clamp(max=max_reflections - 1).expand(len(tokens), -1)
    return torch.gather(tokens[:, :, column], 1, index)


def sequence_loss(
    logits: list[torch.Tensor],
    tokens: torch.Tensor,
    counts: torch.Tensor,
    max_reflections: int,
    field_weights: list[float] | None = None,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(total loss, the loss of every column): logits [B, P, classes] per column, tokens [B, R, 6], counts [B]."""
    position = torch.arange(logits[0].shape[1], device=tokens.device)[None, :]  # [1, P]
    records, field_of = position // len(FIELDS), position % len(FIELDS)
    live = position <= counts[:, None] * len(FIELDS)  # includes STOP
    stop = position == counts[:, None] * len(FIELDS)
    total, parts, head = 0.0, {}, 0
    names = iter(column_names())
    for field, columns in enumerate(FIELD_COLUMNS):
        selected = ((field_of == field) & live).expand(len(tokens), -1)  # [B, P]
        for j, column in enumerate(columns):
            target = targets_of(tokens, records, column, max_reflections)
            if field == 0 and j == 0:
                target = torch.where(stop, torch.full_like(target, STOP), target)
            mask = selected if field == 0 else selected & ~stop
            if mask.any():
                loss = F.cross_entropy(logits[head][mask], target[mask], label_smoothing=label_smoothing)
            else:
                loss = logits[head].sum() * 0.0
            total = total + (1.0 if field_weights is None else field_weights[field]) * loss
            parts[next(names)] = loss.detach()
            head += 1
    return total, parts


def column_accuracy(logits: list[torch.Tensor], tokens: torch.Tensor, counts: torch.Tensor) -> dict[str, float]:
    """Teacher-forced top-1 accuracy of every column over the positions that carry a target (STOP excluded)."""
    position = torch.arange(logits[0].shape[1], device=tokens.device)[None, :]
    records, field_of = position // len(FIELDS), position % len(FIELDS)
    live = position < counts[:, None] * len(FIELDS)
    out, head = {}, 0
    names = iter(column_names())
    for field, columns in enumerate(FIELD_COLUMNS):
        for column in columns:
            mask = (field_of == field).expand(len(tokens), -1) & live
            if mask.any():
                target = targets_of(tokens, records, column, tokens.shape[1])
                accuracy = (logits[head].argmax(-1)[mask] == target[mask]).float().mean().item()
            else:
                accuracy = float("nan")
            out[f"acc_{next(names)}"] = accuracy
            head += 1
    return out
