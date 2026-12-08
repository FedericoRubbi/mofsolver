# position_mlp.py
"""Rescaling of displacement vectors by an MLP of their norm (MiDi's PositionsMLP, without its mean removal: on the
torus there is no centre of mass to remove)."""

import torch
from torch import nn


class PositionsMLP(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, pos: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(pos, dim=-1, keepdim=True)
        return pos * self.mlp(norm) / (norm + self.eps) * node_mask.unsqueeze(-1)
