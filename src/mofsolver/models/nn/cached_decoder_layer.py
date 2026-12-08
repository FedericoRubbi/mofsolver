# cached_decoder_layer.py
"""Pre-norm transformer decoder layer with an incremental cache of keys and values: equivalent to
nn.TransformerDecoderLayer(norm_first=True), written out so that generation reuses past keys and values (O(T) instead of
O(T^2) forward passes over 641 positions)."""

import torch
import torch.nn.functional as F
from torch import nn


class CachedDecoderLayer(nn.Module):
    def __init__(self, width: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.self_attention_norm, self.cross_attention_norm, self.feed_forward_norm = (
            nn.LayerNorm(width) for _ in range(3)
        )
        self.query, self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(4))
        self.cross_query, self.cross_output = nn.Linear(width, width), nn.Linear(width, width)
        self.cross_key_value = nn.Linear(width, 2 * width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(feedforward, width)
        )
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, H D] -> [B, H, T, D]."""
        size, length, _ = x.shape
        return x.view(size, length, self.heads, self.head_width).transpose(1, 2)

    @staticmethod
    def merge(x: torch.Tensor) -> torch.Tensor:
        size, heads, length, width = x.shape
        return x.transpose(1, 2).reshape(size, length, heads * width)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """x [B, T, width] (T = 1 with a cache), memory [B, S, width]."""
        dropout = self.attention_dropout if self.training else 0.0
        h = self.self_attention_norm(x)
        query, key, value = self.split(self.query(h)), self.split(self.key(h)), self.split(self.value(h))
        if cache is None:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True, dropout_p=dropout)
        else:
            if "k" in cache:
                key, value = torch.cat([cache["k"], key], 2), torch.cat([cache["v"], value], 2)
            cache["k"], cache["v"] = key, value
            # one query step against every key so far: causal by construction
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=False, dropout_p=0.0)
        x = x + self.dropout(self.output(self.merge(attended)))
        h = self.cross_attention_norm(x)
        if cache is not None and "mk" in cache:
            memory_key, memory_value = cache["mk"], cache["mv"]
        else:
            memory_key, memory_value = (self.split(part) for part in self.cross_key_value(memory).chunk(2, -1))
            if cache is not None:
                cache["mk"], cache["mv"] = memory_key, memory_value
        attended = F.scaled_dot_product_attention(
            self.split(self.cross_query(h)), memory_key, memory_value, dropout_p=dropout
        )
        x = x + self.dropout(self.cross_output(self.merge(attended)))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))
