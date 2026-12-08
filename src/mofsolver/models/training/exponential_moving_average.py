# exponential_moving_average.py
"""Exponential moving average of the weights of a model, kept in a frozen copy."""

import copy

import torch
from torch import nn


class ExponentialMovingAverage:
    """theta_ema <- d theta_ema + (1 - d) theta after every step; buffers are copied."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.model = model
        self.decay = decay
        self.average = copy.deepcopy(model).eval()
        for parameter in self.average.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self) -> None:
        for averaged, current in zip(self.average.parameters(), self.model.parameters(), strict=True):
            averaged.mul_(self.decay).add_(current.detach(), alpha=1 - self.decay)
        for averaged, current in zip(self.average.buffers(), self.model.buffers(), strict=True):
            averaged.copy_(current)
