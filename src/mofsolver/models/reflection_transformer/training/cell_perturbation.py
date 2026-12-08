# cell_perturbation.py
"""Consistent perturbation of a training pair: the cell changes (edges by up to 3 %, angles by up to 2 degrees) and
every reflection moves with it, recomputed from its Miller indices."""

import math

import torch

from mofsolver.core.crystal.cell_metric import MAX_ANGLE, MIN_ANGLE
from mofsolver.core.diffraction.bragg_geometry import TWO_THETA_MAX, TWO_THETA_MIN
from mofsolver.core.diffraction.powder_pattern import CU_K_ALPHA

EDGE_JITTER, ANGLE_JITTER = 0.03, 2.0  # relative, degrees
DEGREES = 180.0 / math.pi
MAX_SINE = 0.9999


def reciprocal_metric(cells: torch.Tensor) -> torch.Tensor:
    """G* [B, 3, 3] (float32, inverted in float64) of cells (a, b, c, alpha, beta, gamma) [B, 6]."""
    assert cells.shape[1:] == (6,)
    a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
    cos_alpha, cos_beta, cos_gamma = (torch.cos(cells[:, k] / DEGREES) for k in (3, 4, 5))
    metric = torch.stack(
        [
            torch.stack([a * a, a * b * cos_gamma, a * c * cos_beta], -1),
            torch.stack([a * b * cos_gamma, b * b, b * c * cos_alpha], -1),
            torch.stack([a * c * cos_beta, b * c * cos_alpha, c * c], -1),
        ],
        1,
    )
    identity = torch.eye(3, device=cells.device).expand_as(metric)
    return torch.linalg.inv(metric.double() + 1e-9 * identity.double()).float()


def two_theta(hkl: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Bragg angles [B, K] (degrees) of hkl [B, K, 3] in cells [B, 6]; 0 where sin(theta) reaches 1."""
    h = hkl.float()
    q = torch.einsum("bki,bij,bkj->bk", h, reciprocal_metric(cells), h).clamp_min(1e-9)  # 1/d^2
    sine = 0.5 * CU_K_ALPHA * torch.sqrt(q)
    angles = 2.0 * torch.asin(sine.clamp(max=MAX_SINE)) * DEGREES
    return torch.where(sine < MAX_SINE, angles, torch.zeros_like(angles))


def perturbed(
    intensities: torch.Tensor, hkl: torch.Tensor, cells: torch.Tensor, magnitude: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(2theta, intensity, cells): edges scaled by U(1 - 0.03 m, 1 + 0.03 m), angles moved by U(-2 m, 2 m) degrees;
    reflections leaving the window get zero position and intensity."""
    size, device = len(cells), cells.device
    scale = 1.0 + (torch.rand(size, 3, device=device) * (2 * EDGE_JITTER) - EDGE_JITTER) * magnitude
    shift = (torch.rand(size, 3, device=device) * (2 * ANGLE_JITTER) - ANGLE_JITTER) * magnitude
    cells = torch.cat([cells[:, :3] * scale, (cells[:, 3:] + shift).clamp(MIN_ANGLE, MAX_ANGLE)], 1)
    positions = two_theta(hkl, cells)
    inside = (positions > TWO_THETA_MIN) & (positions < TWO_THETA_MAX)
    return positions * inside, intensities * inside, cells
