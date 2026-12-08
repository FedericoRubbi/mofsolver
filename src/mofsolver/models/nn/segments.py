# segments.py
"""Operations on rows grouped into segments (atoms of one linker, slots of one structure), given the segment index of
every row."""

import torch

EMPTY = -1e9


def segment_sizes(segments: torch.Tensor, count: int) -> torch.Tensor:
    return torch.zeros(count, dtype=torch.long, device=segments.device).index_add_(
        0, segments, torch.ones_like(segments)
    )


def segment_mean_max(values: torch.Tensor, segments: torch.Tensor, count: int) -> torch.Tensor:
    """[N, D] -> [count, 2 D]: mean and maximum per segment (zeros for empty segments)."""
    width = values.shape[1]
    total = torch.zeros(count, width, device=values.device).index_add_(0, segments, values)
    ones = torch.ones(len(values), 1, device=values.device)
    sizes = torch.zeros(count, 1, device=values.device).index_add_(0, segments, ones).clamp_min(1)
    maximum = torch.full((count, width), EMPTY, device=values.device)
    maximum = maximum.index_reduce_(0, segments, values, "amax", include_self=True)
    maximum = torch.where(maximum < EMPTY / 10, torch.zeros_like(maximum), maximum)
    return torch.cat([total / sizes, maximum], -1)


def segment_softmax(logits: torch.Tensor, segments: torch.Tensor, count: int) -> torch.Tensor:
    """Softmax of logits [E, H] over the entries of every segment (the incoming edges of a node)."""
    maximum = torch.full((count, logits.shape[1]), EMPTY, device=logits.device)
    maximum = maximum.index_reduce_(0, segments, logits, "amax", include_self=True)
    exponential = torch.exp(logits - maximum[segments])
    total = torch.zeros_like(maximum).index_add_(0, segments, exponential).clamp_min(1e-9)
    return exponential / total[segments]


def edges_within_segments(
    positions: torch.Tensor, sizes: torch.Tensor, cutoff: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(source, destination) of the pairs of distinct rows of a segment closer than cutoff; rows are grouped by segment.

    The pairs are enumerated from the segment sizes, O(sum n^2) instead of O(N^2), and distances are differences of
    nearby coordinates: torch.cdist expands |a|^2 + |b|^2 - 2 a.b, whose cancellation for coordinates about 10 A from
    the origin moves edges across the cutoff and breaks the rotation invariance of the graph. Coincident atoms (d = 0)
    have no direction and are excluded."""
    sizes = sizes.long()
    starts = torch.cumsum(sizes, 0) - sizes
    squares = sizes * sizes
    total = int(squares.sum().item())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.long, device=positions.device)
        return empty, empty
    segment = torch.repeat_interleave(torch.arange(len(sizes), device=positions.device), squares)  # [P]
    local = torch.arange(total, device=positions.device) - (torch.cumsum(squares, 0) - squares)[segment]
    source = starts[segment] + local // sizes[segment]
    destination = starts[segment] + local % sizes[segment]
    distinct = source != destination
    source, destination = source[distinct], destination[distinct]
    distance = (positions[source] - positions[destination]).norm(dim=-1)
    near = (distance < cutoff) & (distance > 1e-6)
    return source[near], destination[near]
