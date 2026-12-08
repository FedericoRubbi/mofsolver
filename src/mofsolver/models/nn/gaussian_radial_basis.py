# gaussian_radial_basis.py
"""Expansion of distances in Gaussian radial basis functions."""

import torch
from torch import nn


class GaussianRadialBasis(nn.Module):
    """phi_k(d) = exp(-gamma (d - c_k)^2), centres c_k evenly spaced on [0, d_max], gamma = (n / d_max)^2."""

    def __init__(self, n_functions: int = 32, max_distance: float = 12.0) -> None:
        super().__init__()
        self.register_buffer("centres", torch.linspace(0, max_distance, n_functions))
        self.gamma = 1.0 / (max_distance / n_functions) ** 2

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (distances.unsqueeze(-1) - self.centres) ** 2)  # [..., n_functions]
