# contrastive_heads.py
"""Projection heads and temperatures of the contrastive pretraining; not used after pretraining."""

import numpy as np
import torch
from torch import nn

DISTANCE_TARGET_DIM = 8


def _mlp(dim_in: int, dim_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim_in, dim_in), nn.SiLU(), nn.Linear(dim_in, dim_out))


class ContrastiveHeads(nn.Module):
    def __init__(
        self,
        graph_dim: int = 256,
        geometry_dim: int = 256,
        graph_atom_dim: int = 256,
        geometry_atom_dim: int = 128,
        projection_dim: int = 128,
        atom_projection_dim: int = 64,
        distance_dim: int = DISTANCE_TARGET_DIM,
    ) -> None:
        super().__init__()
        self.graph_projection = _mlp(graph_dim, projection_dim)
        self.geometry_projection = _mlp(geometry_dim, projection_dim)
        self.graph_atom_projection = _mlp(graph_atom_dim, atom_projection_dim)
        self.geometry_atom_projection = _mlp(geometry_atom_dim, atom_projection_dim)
        self.distance_regression = _mlp(graph_dim, distance_dim)
        self.log_temperature = nn.Parameter(torch.tensor(np.log(0.07), dtype=torch.float32))
        self.log_atom_temperature = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))
