# fourier_features.py
"""Sinusoidal features of a scalar at log-spaced frequencies."""

import math

import torch


def fourier_features(x: torch.Tensor, count: int, max_frequency: float) -> torch.Tensor:
    """[sin(2 pi f_k x), cos(2 pi f_k x)] for f_k log-spaced over [1, max_frequency]: [...] -> [..., 2 count]."""
    frequencies = torch.exp(torch.linspace(0, math.log(max_frequency), count, device=x.device, dtype=x.dtype))
    phase = 2 * math.pi * x[..., None] * frequencies  # [..., count]
    return torch.cat([phase.sin(), phase.cos()], -1)
