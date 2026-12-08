# peak_batch.py
"""Peak lists of B structures as the diffusion models read them."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.representation.reflections.reflection_bins import (
    MIN_INTENSITY,
    intensity_level,
    intensity_of_level,
    two_theta_bin,
    two_theta_of_bin,
)
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS


@dataclass
class PeakBatch:
    """At most MAX_REFLECTIONS live peaks per list, first, ordered by 2theta (ties by decreasing intensity) and
    quantised as the Reflection Transformer's lists; labels and metric only in training batches."""

    two_theta: torch.Tensor  # [B, R] float64, bin centres
    two_theta_bin: torch.Tensor  # [B, R] long
    intensity_level: torch.Tensor  # [B, R] long
    mask: torch.Tensor  # [B, R] bool, live peaks
    labels: torch.Tensor | None = None  # [B, R, 3] long, IGNORE on dead peaks
    metric: torch.Tensor | None = None  # [B, 3, 3] float64

    def __post_init__(self) -> None:
        assert self.two_theta.shape == self.two_theta_bin.shape == self.intensity_level.shape == self.mask.shape
        assert self.labels is None or self.labels.shape == (*self.mask.shape, 3)

    @classmethod
    def from_lists(
        cls, two_thetas: Sequence[np.ndarray], intensities: Sequence[np.ndarray], device: torch.device
    ) -> "PeakBatch":
        """Unlabelled batch of lists of 2theta (degrees) and relative intensity."""
        size = len(two_thetas)
        two_theta = torch.zeros(size, MAX_REFLECTIONS, dtype=torch.float64, device=device)
        intensity = torch.zeros(size, MAX_REFLECTIONS, dtype=torch.float64, device=device)
        mask = torch.zeros(size, MAX_REFLECTIONS, dtype=torch.bool, device=device)
        for row, (positions, values) in enumerate(zip(two_thetas, intensities, strict=True)):
            positions, values = np.asarray(positions, np.float64), np.asarray(values, np.float64)
            inside = (positions > TWO_THETA_MIN) & (positions < TWO_THETA_MAX)
            positions, values = positions[inside], values[inside]
            order = np.lexsort((-values, positions))[:MAX_REFLECTIONS]
            count = len(order)
            two_theta[row, :count] = torch.as_tensor(positions[order])
            intensity[row, :count] = torch.as_tensor(values[order])
            mask[row, :count] = True
        bins = two_theta_bin(two_theta)
        return cls(two_theta_of_bin(bins), bins, intensity_level(intensity.clamp(min=MIN_INTENSITY)), mask)

    def lists(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(2theta [n], I [n]) of the live peaks of every list, as quantised."""
        counts = self.mask.sum(1).tolist()
        two_theta = self.two_theta.cpu().numpy()
        intensity = intensity_of_level(self.intensity_level).cpu().numpy()
        return [(two_theta[row, :count], intensity[row, :count]) for row, count in enumerate(counts)]
