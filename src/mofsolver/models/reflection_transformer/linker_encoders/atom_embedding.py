# atom_embedding.py
"""Element embedding of the atoms of a linker, with the size of the linker on every atom: local message passing does not
determine the size of a molecule within a few layers."""

import torch
from torch import nn

MAX_ATOMIC_NUMBER = 100
SIZE_CHANNELS = 4


class AtomEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.element_embedding = nn.Embedding(MAX_ATOMIC_NUMBER + 1, width - SIZE_CHANNELS)

    def forward(self, atomic_numbers: torch.Tensor, segments: torch.Tensor, atom_counts: torch.Tensor) -> torch.Tensor:
        """[M] -> [M, width]: the embedding, then n / 50, ln(n) / 5, n > 30, n > 60 of the linker size n."""
        size = atom_counts[segments].clamp(1, 200)
        channels = [size / 50.0, size.log() / 5.0, (size > 30).float(), (size > 60).float()]
        return torch.cat([self.element_embedding(atomic_numbers), torch.stack(channels, -1)], -1)
