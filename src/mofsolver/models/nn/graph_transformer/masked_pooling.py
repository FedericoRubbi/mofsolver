# masked_pooling.py
"""Mean, minimum, maximum and variance of features over masked axes, projected by a linear layer (MiDi's Xtoy, Etoy
and EtoX)."""

import torch
from torch import nn

FAR = 1e5


class MaskedPooling(nn.Module):
    def __init__(self, width: int, output: int, dims: tuple[int, ...]) -> None:
        super().__init__()
        self.dims = dims
        self.lin = nn.Linear(4 * width, output)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """values and mask (broadcast to the shape of values) [..., width] -> [kept axes..., output]."""
        mask = mask.expand_as(values)
        outside = 1 - mask.float()
        count = torch.sum(mask, dim=self.dims)
        mean = values.sum(dim=self.dims) / count
        minimum, maximum = values + FAR * outside, values - FAR * outside
        for dim in sorted(self.dims, reverse=True):
            minimum, maximum = minimum.min(dim=dim)[0], maximum.max(dim=dim)[0]
        expanded = mean
        for dim in sorted(self.dims):
            expanded = expanded.unsqueeze(dim)
        variance = torch.sum(((values - expanded) ** 2) * mask, dim=self.dims) / count
        return self.lin(torch.cat((mean, minimum, maximum, variance), dim=-1))
