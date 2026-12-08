# se3_norm.py
"""Normalisation of displacements by their mean norm over the nodes, times a learned scale (MiDi's SE3Norm)."""

import torch
from torch import nn


class SE3Norm(nn.Module):
    def __init__(self, eps: float = 1e-5, init_weight: float = 1.0) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((1,), float(init_weight)))

    def forward(self, pos: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(pos, dim=-1, keepdim=True)
        mean_norm = torch.sum(norm, dim=1, keepdim=True) / torch.sum(node_mask, dim=1, keepdim=True)
        return self.weight * pos / (mean_norm + self.eps)
