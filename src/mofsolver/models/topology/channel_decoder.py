# channel_decoder.py
"""Logits of the channels of every metal-block pair: a small transformer over the K channel ranks. Token k is the atom
feature of candidate k, its own state and the occupancy of rank k by the other metals, plus the pair context; the
attention bias comes from the relation class of two candidates (their graph distance in the linker). This lets two
metals avoid the same donor and lets chelating or bridging patterns form between automorphic candidates."""

import torch
from torch import nn

from mofsolver.core.representation.coarse.roles import RELATION_CLASSES

from .channel_attention_layer import ChannelAttentionLayer


class ChannelDecoder(nn.Module):
    def __init__(
        self,
        context: int,
        atom: int,
        occupancy: int,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        relations: int = RELATION_CLASSES,
    ) -> None:
        super().__init__()
        self.token_projection = nn.Linear(atom + 3 + occupancy, width)
        self.context_projection = nn.Linear(context, width)
        self.relation_bias = nn.Embedding(relations, heads)
        self.layers = nn.ModuleList([ChannelAttentionLayer(width, heads, dropout) for _ in range(layers)])
        self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(
        self, tokens: torch.Tensor, context: torch.Tensor, relations: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """tokens [P, K, t], context [P, c], relations [P, K, K], valid [P, K] -> logits [P, K, 2]."""
        x = self.token_projection(tokens) + self.context_projection(context).unsqueeze(1)
        bias = self.relation_bias(relations).permute(0, 3, 1, 2)  # [P, heads, K, K]
        mask = valid.unsqueeze(1).unsqueeze(1)
        for layer in self.layers:
            x = layer(x, bias, mask)
        return self.output(x) * valid.unsqueeze(-1).float()
