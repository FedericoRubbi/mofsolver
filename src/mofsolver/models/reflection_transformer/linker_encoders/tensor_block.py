# tensor_block.py
"""One block of the Cartesian-tensor transformer: attention from invariants, equivariant vector and rank-2 messages, and
their invariants fed back to the scalars."""

import math

import torch
from torch import nn

from mofsolver.models.nn.segments import segment_softmax

RADIAL_FUNCTIONS = 16


class TensorBlock(nn.Module):
    def __init__(self, width: int, heads: int, channels: int) -> None:
        super().__init__()
        self.heads, self.head_width, self.channels = heads, width // heads, channels
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.radial_projection = nn.Linear(RADIAL_FUNCTIONS, width)
        self.vector_gate = nn.Linear(width, channels)
        self.tensor_gate = nn.Linear(width, channels)
        self.invariant_projection = nn.Linear(3 * channels, width)
        self.mlp = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.register_buffer("radial_centres", torch.linspace(0, 1, RADIAL_FUNCTIONS))

    def forward(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        tensors: torch.Tensor,
        edges: tuple[torch.Tensor, torch.Tensor],
        directions: torch.Tensor,
        distances: torch.Tensor,
        cutoff: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """scalars [N, D], vectors [N, C, 3], tensors [N, C, 3, 3]; edges (source, destination) [E] with unit directions
        [E, 3] and distances [E, 1]. The attention logits depend on scalars and distances only (invariant); the key adds
        Gaussian radial functions of d / cutoff and the weights fade with 0.5 (cos(pi d / cutoff) + 1)."""
        source, destination = edges
        count, width = len(source), scalars.shape[1]
        query = self.query(scalars)[destination].view(count, self.heads, self.head_width)
        u = (distances / cutoff).clamp(0, 1)
        radial = torch.exp(-((u - self.radial_centres) ** 2) / (2 * (1.0 / RADIAL_FUNCTIONS) ** 2))  # [E, 16]
        envelope = 0.5 * (torch.cos(math.pi * u) + 1.0)
        key = (self.key(scalars)[source] + self.radial_projection(radial)).view(count, self.heads, self.head_width)
        logits = (query * key).sum(-1) / math.sqrt(self.head_width)  # [E, H]
        weights = segment_softmax(logits, destination, len(scalars)) * envelope
        values = self.value(scalars)[source].view(count, self.heads, self.head_width) * weights.unsqueeze(-1)
        messages = torch.zeros(len(scalars), self.heads, self.head_width, device=scalars.device)
        messages = messages.index_add_(0, destination, values).reshape(len(scalars), width)
        # equivariant streams: vectors along the edge direction, rank-2 from its outer product
        vector_gate = self.vector_gate(scalars)[source] * weights.mean(-1, keepdim=True)  # [E, C]
        tensor_gate = self.tensor_gate(scalars)[source] * weights.mean(-1, keepdim=True)
        new_vectors = torch.zeros_like(vectors).index_add_(
            0, destination, vector_gate.unsqueeze(-1) * directions.unsqueeze(1)
        )
        outer = directions.unsqueeze(-1) * directions.unsqueeze(-2)  # [E, 3, 3]
        new_tensors = torch.zeros_like(tensors).index_add_(
            0, destination, tensor_gate[..., None, None] * outer.unsqueeze(1)
        )
        vectors, tensors = vectors + new_vectors, tensors + new_tensors
        # invariants |v|^2, tr T and ||T||^2 back to the scalars
        norms = (vectors * vectors).sum(-1)  # [N, C]
        traces = tensors.diagonal(dim1=-2, dim2=-1).sum(-1)
        tensor_norms = (tensors * tensors).sum((-2, -1))
        scalars = self.norm(
            scalars + messages + self.invariant_projection(torch.cat([norms, traces, tensor_norms], -1))
        )
        return scalars + self.mlp(torch.cat([scalars, messages], -1)), vectors, tensors
