# channel_attention_layer.py
"""Post-norm self-attention layer over the K channel ranks of a metal-block pair, with an additive attention bias."""

import math

import torch
from torch import nn


class ChannelAttentionLayer(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.query, self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(4))
        self.attention_norm, self.feed_forward_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        layers = [nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * width, width)]
        self.feed_forward = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [P, K, d], bias [P, heads, K, K], mask [P, 1, 1, K] (valid keys)."""
        pairs, ranks, width = x.shape

        def heads(projection: nn.Linear) -> torch.Tensor:
            return projection(x).view(pairs, ranks, self.heads, self.head_width).transpose(1, 2)

        query, key, value = heads(self.query), heads(self.key), heads(self.value)
        scores = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_width) + bias
        attention = scores.masked_fill(~mask, -1e9).softmax(-1)
        x = self.attention_norm(x + self.output((attention @ value).transpose(1, 2).reshape(pairs, ranks, width)))
        return self.feed_forward_norm(x + self.feed_forward(x))
