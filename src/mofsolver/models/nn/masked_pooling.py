# masked_pooling.py
"""Pooling of atom embeddings over the real atoms of a padded batch."""

import torch
from torch import nn


class MaskedPooling(nn.Module):
    """[sum / sqrt(n) ; mean ; attention-weighted sum] over the n real atoms, attention weights softmax(w . h_i)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, atoms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, n, dim = atoms.shape
        assert mask.shape == (batch, n)
        weights = mask.unsqueeze(-1).float()  # [B, N, 1]
        count = weights.sum(1).clamp(min=1)  # [B, 1]
        total = (atoms * weights).sum(1)  # [B, d]
        scores = self.score(atoms).squeeze(-1).masked_fill(~mask, -1e9)  # [B, N]
        attention = torch.softmax(scores, 1).unsqueeze(-1)  # [B, N, 1]
        pooled = torch.cat([total / count.sqrt(), total / count, (attention * atoms).sum(1)], -1)  # [B, 3d]
        assert pooled.shape == (batch, 3 * dim)
        return pooled
