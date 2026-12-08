# test_diffusion.py
"""Wrapped-normal diffusion of the coordinates of Topology MiDi."""

import torch

from mofsolver.models.nn.sigma_schedule import SigmaSchedule
from mofsolver.models.nn.wrapped_normal import d_log_wrapped_normal


def test_score_convention() -> None:
    """The target is minus the gradient of log p (the convention of DiffCSP): positive for a positive displacement,
    odd and periodic."""
    x, sigma = torch.tensor([0.1, -0.1, 1.1]), torch.full((3,), 0.1)
    score = d_log_wrapped_normal(x, sigma)
    assert score[0] > 0 > score[1]
    assert torch.allclose(score[0], -score[1]) and torch.allclose(score[0], score[2], rtol=1e-3)


def test_schedule_ends() -> None:
    schedule = SigmaSchedule(500, 0.005, 0.5)
    assert abs(float(schedule.sigmas[-1]) - 0.5) < 1e-6
