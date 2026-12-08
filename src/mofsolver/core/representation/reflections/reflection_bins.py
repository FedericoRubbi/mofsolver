# reflection_bins.py
"""Quantisation of reflection lists as the Reflection Transformer emits them: 2theta in bins of 0.01 degrees over the
half-open window [3, 30), split into coarse bins of 0.25 degrees and fine bins of 0.01, intensities on 64 logarithmic
levels over [0.01, 1]. Every function takes NumPy arrays or torch tensors (on any device); each keeps the arithmetic of
its own library, so that cached and freshly computed lists agree bit for bit."""

import math

import numpy as np
import torch

from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN

Values = np.ndarray | torch.Tensor

TWO_THETA_BIN, COARSE_BIN = 0.01, 0.25  # degrees
COARSE_BINS = round((TWO_THETA_MAX - TWO_THETA_MIN) / COARSE_BIN)  # 108
FINE_BINS = round(COARSE_BIN / TWO_THETA_BIN)  # 25
TWO_THETA_BINS = COARSE_BINS * FINE_BINS  # 2700: the highest bin, 29.99 degrees, stays inside the coarse table
MIN_INTENSITY = 0.01
INTENSITY_LEVELS = 64


def two_theta_bin(two_theta: Values) -> Values:
    if isinstance(two_theta, torch.Tensor):
        return torch.round((two_theta - TWO_THETA_MIN) / TWO_THETA_BIN).clamp(0, TWO_THETA_BINS - 1).long()
    return np.clip(np.rint((two_theta - TWO_THETA_MIN) / TWO_THETA_BIN), 0, TWO_THETA_BINS - 1).astype(np.int64)


def two_theta_of_bin(index: Values) -> Values:
    if isinstance(index, torch.Tensor):
        return TWO_THETA_MIN + index.double() * TWO_THETA_BIN
    return TWO_THETA_MIN + np.asarray(index, dtype=np.float64) * TWO_THETA_BIN


def coarse_and_fine(index: Values) -> tuple[Values, Values]:
    """The coarse bin (0.25 degrees) and the fine bin within it of a 2theta bin."""
    if isinstance(index, torch.Tensor):
        coarse = (index // FINE_BINS).clamp(0, COARSE_BINS - 1)
    else:
        coarse = np.clip(index // FINE_BINS, 0, COARSE_BINS - 1)
    return coarse, index - coarse * FINE_BINS


def two_theta_of_coarse_and_fine(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    return two_theta_of_bin(np.asarray(coarse, dtype=np.int64) * FINE_BINS + np.asarray(fine, dtype=np.int64))


def intensity_level(intensity: Values) -> Values:
    """round(u (L - 1)) of u = ln(I / I_min) / ln(1 / I_min), I clipped to [I_min, 1]."""
    if isinstance(intensity, torch.Tensor):
        u = torch.log(intensity.clamp(MIN_INTENSITY, 1.0) / MIN_INTENSITY) / math.log(1.0 / MIN_INTENSITY)
        return torch.round(u * (INTENSITY_LEVELS - 1)).clamp(0, INTENSITY_LEVELS - 1).long()
    clipped = np.clip(np.asarray(intensity, dtype=np.float64), MIN_INTENSITY, 1.0)
    u = np.log(clipped / MIN_INTENSITY) / np.log(1.0 / MIN_INTENSITY)
    return np.clip(np.rint(u * (INTENSITY_LEVELS - 1)), 0, INTENSITY_LEVELS - 1).astype(np.int64)


def intensity_of_level(level: Values) -> Values:
    if isinstance(level, torch.Tensor):
        return MIN_INTENSITY * torch.exp(level.double() / (INTENSITY_LEVELS - 1) * math.log(1.0 / MIN_INTENSITY))
    u = np.asarray(level, dtype=np.float64) / (INTENSITY_LEVELS - 1)
    return MIN_INTENSITY * np.exp(u * np.log(1.0 / MIN_INTENSITY))
