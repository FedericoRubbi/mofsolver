# reflection_targets.py
"""Target lists of training pairs: the observable reflections of every structure as token records."""

import torch

from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.representation.reflections.reflection_bins import (
    MIN_INTENSITY,
    coarse_and_fine,
    intensity_level,
    two_theta_bin,
)
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS, index_class

TIE_WEIGHT = 1e-6  # far below the 0.01 degree bins: ties of 2theta only, broken by decreasing intensity
DEAD_KEY = 1e9


def targets(
    positions: torch.Tensor,
    intensities: torch.Tensor,
    hkl: torch.Tensor,
    counts: torch.Tensor,
    max_reflections: int = MAX_REFLECTIONS,
    min_intensity: float = MIN_INTENSITY,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sticks [B, K] (hkl [B, K, 3]) -> (tokens [B, R, 6] int64, counts [B]): the reflections inside the window and
    above min_intensity in 2theta order, at most max_reflections; records beyond the count are zero."""
    size, width = positions.shape
    live = torch.arange(width, device=positions.device)[None, :] < counts[:, None]
    live = live & (positions > TWO_THETA_MIN) & (positions < TWO_THETA_MAX) & (intensities > min_intensity)
    key = torch.where(live, positions - TIE_WEIGHT * intensities, torch.full_like(positions, DEAD_KEY))
    order = key.argsort(dim=1)[:, :max_reflections]  # [B, R]
    sorted_positions, sorted_intensities = torch.gather(positions, 1, order), torch.gather(intensities, 1, order)
    sorted_hkl = torch.gather(hkl, 1, order[:, :, None].expand(-1, -1, 3))
    keep = torch.gather(live, 1, order)
    coarse, fine = coarse_and_fine(two_theta_bin(sorted_positions))
    columns = [index_class(sorted_hkl[..., j]) for j in range(3)] + [coarse, fine, intensity_level(sorted_intensities)]
    tokens = torch.stack(columns, dim=-1)  # [B, R, 6]
    return tokens * keep[:, :, None].long(), live.sum(1).clamp(max=order.shape[1])
