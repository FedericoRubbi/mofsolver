# geometry_attention_layer.py
"""Transformer layer over atoms with pair features entering both the attention logits and the values."""

import math

import torch
from torch import nn


class GeometryAttentionLayer(nn.Module):
    """a_ijh = q_ih . k_jh / sqrt(d_k) + w_h . p_ij,   o_ih = sum_j softmax_j(a_ijh) (v_jh + W_h p_ij),
    followed by residual LayerNorms around the attention and the feed-forward block."""

    def __init__(self, dim: int, heads: int, pair_dim: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.query, self.key, self.value = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.pair_bias = nn.Linear(pair_dim, heads)
        self.pair_value = nn.Linear(pair_dim, dim)
        self.output = nn.Linear(dim, dim)
        self.attention_norm, self.feed_forward_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, atoms: torch.Tensor, pairs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, n, dim = atoms.shape
        assert pairs.shape[:3] == (batch, n, n) and mask.shape == (batch, n)
        split = (batch, n, self.heads, self.head_dim)
        query, key, value = self.query(atoms).view(split), self.key(atoms).view(split), self.value(atoms).view(split)
        content = torch.einsum("bihd,bjhd->bijh", query, key) / math.sqrt(self.head_dim)  # [B, N, N, H]
        logits = content + self.pair_bias(pairs)  # [B, N, N, H]
        logits = logits.masked_fill(~mask.unsqueeze(1).unsqueeze(-1), -1e9)
        attention = torch.softmax(logits, 2)  # [B, N, N, H]
        pair_values = self.pair_value(pairs).view(batch, n, n, self.heads, self.head_dim)  # [B, N, N, H, d_k]
        out = torch.einsum("bijh,bjhd->bihd", attention, value)  # [B, N, H, d_k]
        out = out + torch.einsum("bijh,bijhd->bihd", attention, pair_values)  # [B, N, H, d_k]
        atoms = self.attention_norm(atoms + self.dropout(self.output(out.reshape(batch, n, dim))))  # [B, N, d]
        return self.feed_forward_norm(atoms + self.feed_forward(atoms)) * mask.unsqueeze(-1)  # [B, N, d]
