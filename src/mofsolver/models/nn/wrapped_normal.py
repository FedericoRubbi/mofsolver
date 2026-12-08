# wrapped_normal.py
"""Gradient of the log-density of the wrapped normal distribution on the unit torus, p(x) = sum over images i of
exp(-(x + i)^2 / 2 sigma^2)."""

import torch

IMAGES = 10


def d_log_wrapped_normal(
    x: torch.Tensor, sigma: torch.Tensor, images: int = IMAGES, period: float = 1.0
) -> torch.Tensor:
    """sum_i w_i (x + i) / sigma^2 with w_i the weights of the images, minus the score (XtalNet's quantity, pointing
    from f_0 to f_t). The weights are a softmax over the images, finite where every image underflows."""
    shifts = torch.arange(-images, images + 1, device=x.device, dtype=x.dtype) * period
    shifted = x.unsqueeze(-1) + shifts  # [..., 2 images + 1]
    weights = torch.softmax(-(shifted**2) / (2 * sigma.unsqueeze(-1) ** 2), dim=-1)
    return (weights * shifted).sum(-1) / sigma**2


def score_norm(sigma: torch.Tensor, period: float = 1.0, samples: int = 10000) -> torch.Tensor:
    """E[(d log p)^2] per sigma [T], from `samples` draws of the wrapped normal (global random state)."""
    sigmas = sigma[None, :].repeat(samples, 1)
    x = (sigma * torch.randn_like(sigmas)) % period
    return (d_log_wrapped_normal(x, sigmas, period=period) ** 2).mean(dim=0)
