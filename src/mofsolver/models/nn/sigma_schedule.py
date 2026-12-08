# sigma_schedule.py
"""Wrapped-normal variance-exploding diffusion of the fractional coordinates (thesis, Equation of the forward process):
f_t = (f_0 + sigma_t eps) mod 1 with geometric sigma_t, and the regression target of the score."""

import numpy as np
import torch

from .wrapped_normal import d_log_wrapped_normal, score_norm


class SigmaSchedule(torch.nn.Module):
    """sigmas [T + 1] (index 0 is sigma = 0) and sigmas_norm, E[(d log p)^2] at each sigma, which normalises the
    target; the norm is estimated once with the random seed 0."""

    def __init__(self, timesteps: int, sigma_begin: float = 0.005, sigma_end: float = 0.5) -> None:
        super().__init__()
        self.timesteps, self.sigma_begin, self.sigma_end = timesteps, sigma_begin, sigma_end
        sigmas = torch.FloatTensor(np.exp(np.linspace(np.log(sigma_begin), np.log(sigma_end), timesteps)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            norms = score_norm(sigmas)
        self.register_buffer("sigmas", torch.cat([torch.zeros([1]), sigmas]))
        self.register_buffer("sigmas_norm", torch.cat([torch.ones([1]), norms]))

    def corrupt(
        self, fractional: torch.Tensor, time: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(f_t, eps) for f_0 [B, N, 3] at times [B]."""
        noise = torch.randn(fractional.shape, device=fractional.device, generator=generator)
        return (fractional + self.sigmas[time].view(-1, 1, 1) * noise) % 1.0, noise

    def score_target(self, noisy: torch.Tensor, clean: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """d log p(f_t - f_0; sigma_t) / sqrt(sigma_norm): periodic in the difference, so that wrapped and unwrapped
        differences give the same value."""
        sigma, norm = self.sigmas[time].view(-1, 1, 1), self.sigmas_norm[time].view(-1, 1, 1)
        return d_log_wrapped_normal(noisy - clean, sigma) / norm.sqrt()
