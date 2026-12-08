# transformer_trunk.py
"""Pre-norm bidirectional transformer encoder followed by a LayerNorm."""

import torch
from torch import nn


class TransformerTrunk(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            width, heads, feedforward, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        """[B, L, width] -> [B, L, width]; padding [B, L] is True on the tokens to ignore."""
        assert padding is None or padding.shape == tokens.shape[:2]
        return self.norm(self.encoder(tokens, src_key_padding_mask=padding))
