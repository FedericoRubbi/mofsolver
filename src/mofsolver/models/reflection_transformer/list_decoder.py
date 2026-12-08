# list_decoder.py
"""Causal decoder over the flattened (record, field) stream of a reflection list: position 0 is the start token, input
position p holds token p - 1, whose field is (p - 1) mod 5."""

import torch
from torch import nn

from mofsolver.core.representation.reflections.reflection_tokens import COLUMN_CLASSES, FIELD_COLUMNS, FIELDS
from mofsolver.models.nn.cached_decoder_layer import CachedDecoderLayer

START_FIELD = len(FIELDS)  # the field row of the start token


class ListDecoder(nn.Module):
    """One embedding table and one output head per stored column; the 2theta position sums its two embeddings and is
    predicted by two heads."""

    def __init__(
        self, width: int, layers: int, heads: int, feedforward: int, dropout: float, max_reflections: int
    ) -> None:
        super().__init__()
        self.length = max_reflections * len(FIELDS) + 1
        self.start_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.column_embeddings = nn.ModuleList([nn.Embedding(n, width) for classes in COLUMN_CLASSES for n in classes])
        self.positions = nn.Parameter(torch.randn(1, self.length, width) * 0.02)
        self.field_embeddings = nn.Parameter(torch.randn(len(FIELDS) + 1, width) * 0.02)
        self.layers = nn.ModuleList([CachedDecoderLayer(width, heads, feedforward, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.column_heads = nn.ModuleList([nn.Linear(width, n) for classes in COLUMN_CLASSES for n in classes])
        self.dropout = nn.Dropout(dropout)

    def embed_stream(self, tokens: torch.Tensor, positions: int) -> torch.Tensor:
        """tokens [B, R, 6] -> the first `positions` input embeddings [B, P, width], the start token first."""
        size, records = tokens.shape[:2]
        fields = [sum(self.column_embeddings[c](tokens[:, :, c]) for c in columns) for columns in FIELD_COLUMNS]
        stream = torch.stack(fields, 2).reshape(size, records * len(FIELDS), -1)  # [B, 5 R, width]
        h = torch.cat([self.start_token.expand(size, -1, -1), stream], 1)[:, :positions]
        position = torch.arange(positions, device=tokens.device)
        field = torch.where(position == 0, torch.full_like(position, START_FIELD), (position - 1) % len(FIELDS))
        return self.dropout(h + self.positions[:, :positions] + self.field_embeddings[field][None])

    def embed_position(self, record: torch.Tensor, position: int) -> torch.Tensor:
        """The input embedding [B, 1, width] of one position: the start token, or the field of token position - 1 read
        from its record [B, 6]."""
        if position == 0:
            h, field = self.start_token.expand(len(record), -1, -1), START_FIELD
        else:
            field = (position - 1) % len(FIELDS)
            h = sum(self.column_embeddings[c](record[:, c]) for c in FIELD_COLUMNS[field])[:, None]
        return self.dropout(h + self.positions[:, position : position + 1] + self.field_embeddings[field][None, None])

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor, positions: int) -> list[torch.Tensor]:
        """Teacher-forced logits, one [B, P, classes] per column."""
        h = self.embed_stream(tokens, positions)
        for layer in self.layers:
            h = layer(h, memory, None)
        return [head(self.norm(h)) for head in self.column_heads]

    def step(self, x: torch.Tensor, memory: torch.Tensor, caches: list[dict]) -> list[torch.Tensor]:
        """Logits of one position, using and updating the per-layer caches."""
        for layer, cache in zip(self.layers, caches, strict=True):
            x = layer(x, memory, cache)
        h = self.norm(x)
        return [head(h) for head in self.column_heads]
