# patch_encoder.py
"""The profile as a sequence of patches of 16 grid points, with an optional conditioning token in front, encoded by a
bidirectional transformer."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from mofsolver.core.diffraction.profile_rendering import GRID_POINTS
from mofsolver.models.nn.transformer_trunk import TransformerTrunk

PATCH = 16


class PatchEncoder(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.patches = math.ceil(GRID_POINTS / PATCH)  # 85, the profile zero-padded to 1360 points
        self.patch_projection = nn.Linear(PATCH, width)
        self.positions = nn.Parameter(torch.randn(1, self.patches, width) * 0.02)
        self.trunk = TransformerTrunk(width, layers, heads, feedforward, dropout)

    def forward(self, profile: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        """[B, 1351] and [B, 1, width] -> memory [B, (1 +) 85, width]."""
        assert profile.shape[1:] == (GRID_POINTS,)
        padded = F.pad(profile, (0, self.patches * PATCH - GRID_POINTS))
        tokens = self.patch_projection(padded.view(len(profile), self.patches, PATCH)) + self.positions
        if condition is not None:
            tokens = torch.cat([condition, tokens], 1)
        return self.trunk(tokens)
