# periodic_geometry.py
"""Translation-invariant periodic pair features of fractional coordinates: Fourier features of f_i - f_j, Gaussian
radial functions of the minimum-image distance, and the smooth periodic displacement sin(2 pi d) / 2 pi."""

import math

import torch
from torch import nn


class PeriodicGeometry(nn.Module):
    def __init__(self, frequencies: int = 3, radial: int = 16, radial_max: float = 16.0) -> None:
        super().__init__()
        self.register_buffer("freqs", 2 * math.pi * torch.arange(1, frequencies + 1).float())
        self.register_buffer("centers", torch.linspace(0, radial_max, radial))
        self.gamma = 1.0 / (radial_max / radial) ** 2
        self.dim = 6 * frequencies + radial

    def forward(self, pos: torch.Tensor, lattice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pos [B, n, 3] fractional, lattice [B, 3, 3] rows -> (features [B, n, n, dim], displacement [B, n, n, 3])."""
        delta = pos.unsqueeze(2) - pos.unsqueeze(1)  # f_i - f_j  [B, n, n, 3]
        phase = delta.unsqueeze(-1) * self.freqs  # [B, n, n, 3, F]
        fourier = torch.cat((torch.sin(phase), torch.cos(phase)), -1).flatten(-2)
        wrapped = delta - torch.round(delta)
        distance = torch.einsum("bijk,bkl->bijl", wrapped, lattice).norm(dim=-1, keepdim=True)
        radial = torch.exp(-self.gamma * (distance - self.centers) ** 2)
        direction = torch.sin(2 * math.pi * delta) / (2 * math.pi)
        return torch.cat((fourier, radial), -1), direction
