# peak_embedding.py
"""Tokens of the observed peaks, shared by the two diffusion models."""

import math

import torch
from torch import nn

from mofsolver.core.diffraction.powder_pattern import CU_K_ALPHA
from mofsolver.core.representation.reflections.reflection_bins import INTENSITY_LEVELS
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS
from mofsolver.models.nn.fourier_features import fourier_features

from .cell_coordinates import q_from_two_theta
from .peak_batch import PeakBatch

Q_MAX = float((2 * math.sin(math.radians(15.0)) / CU_K_ALPHA) ** 2)  # Q at 2theta = 30 degrees
LOG_Q_MIN = math.log(float((2 * math.sin(math.radians(1.4)) / CU_K_ALPHA) ** 2) / Q_MAX)  # ln(Q / Q_max), 2.8 degrees
LOG_FREQUENCIES, LOG_MAX_FREQUENCY = 16, 4096.0
LINEAR_FREQUENCIES, LINEAR_MAX_FREQUENCY = 12, 2048.0


class PeakEmbedding(nn.Module):
    """Fourier features of u = ln(Q / Q_max) rescaled to about [0, 1] and of Q / Q_max (float64) through an MLP, plus
    embeddings of the intensity level and of the rank in the list."""

    def __init__(self, width: int) -> None:
        super().__init__()
        features = 2 * LOG_FREQUENCIES + 2 * LINEAR_FREQUENCIES
        self.feature_mlp = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, width))
        self.intensity_embedding = nn.Embedding(INTENSITY_LEVELS, width)
        self.rank_embedding = nn.Embedding(MAX_REFLECTIONS, width)

    def forward(self, batch: PeakBatch) -> torch.Tensor:
        """-> [B, R, width]."""
        q = q_from_two_theta(batch.two_theta).clamp(min=1e-8) / Q_MAX  # [B, R] float64
        u = (torch.log(q) - LOG_Q_MIN) / (-LOG_Q_MIN)
        log_features = fourier_features(u, LOG_FREQUENCIES, LOG_MAX_FREQUENCY)
        linear_features = fourier_features(q, LINEAR_FREQUENCIES, LINEAR_MAX_FREQUENCY)
        features = torch.cat([log_features, linear_features], -1).float()  # [B, R, 56]
        rank = self.rank_embedding(torch.arange(batch.two_theta.shape[1], device=q.device))[None]  # [1, R, width]
        return self.feature_mlp(features) + self.intensity_embedding(batch.intensity_level) + rank
