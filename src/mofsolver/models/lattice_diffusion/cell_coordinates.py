# cell_coordinates.py
"""Batched torch counterparts of bragg_geometry and cell_metric: Q of 2theta, cells and metrics G [B, 3, 3], and the
cell coordinates y = (ln a, ln b, ln c, cos alpha, cos beta, cos gamma) of the Lattice DDPM."""

import torch

from mofsolver.core.crystal.cell_metric import VECTOR_COLUMNS, VECTOR_ROWS
from mofsolver.core.diffraction.powder_pattern import CU_K_ALPHA

MAX_COSINE = 0.999


def q_from_two_theta(two_theta: torch.Tensor) -> torch.Tensor:
    """Q = (2 sin(theta) / lambda)^2."""
    return (2.0 * torch.sin(torch.deg2rad(0.5 * two_theta)) / CU_K_ALPHA) ** 2


def two_theta_from_q(q: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.rad2deg(torch.asin((0.5 * CU_K_ALPHA * q.clamp(min=0).sqrt()).clamp(max=1.0)))


def cell_from_metric(metric: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] -> [B, 6] (a, b, c, alpha, beta, gamma in degrees)."""
    assert metric.shape[1:] == (3, 3)
    edges = torch.diagonal(metric, dim1=1, dim2=2).clamp(min=1e-9).sqrt()  # [B, 3]
    cos_alpha = metric[:, 1, 2] / (edges[:, 1] * edges[:, 2])
    cos_beta = metric[:, 0, 2] / (edges[:, 0] * edges[:, 2])
    cos_gamma = metric[:, 0, 1] / (edges[:, 0] * edges[:, 1])
    angles = torch.rad2deg(torch.acos(torch.stack([cos_alpha, cos_beta, cos_gamma], 1).clamp(-1, 1)))  # [B, 3]
    return torch.cat([edges, angles], 1)


def metric_from_cell(cell: torch.Tensor) -> torch.Tensor:
    assert cell.shape[1:] == (6,)
    cosines = (torch.cos(torch.deg2rad(cell[:, k])) for k in (3, 4, 5))
    return _metric(cell[:, 0], cell[:, 1], cell[:, 2], *cosines)


def cell_coordinates(metric: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] -> y [B, 6]."""
    cell = cell_from_metric(metric)
    return torch.cat([cell[:, :3].log(), torch.cos(torch.deg2rad(cell[:, 3:]))], 1)


def metric_from_cell_coordinates(coordinates: torch.Tensor) -> torch.Tensor:
    """y [B, 6] -> [B, 3, 3], the cosines clipped to +-0.999."""
    assert coordinates.shape[1:] == (6,)
    a, b, c = (coordinates[:, k].exp() for k in (0, 1, 2))
    cosines = (coordinates[:, k].clamp(-MAX_COSINE, MAX_COSINE) for k in (3, 4, 5))
    return _metric(a, b, c, *cosines)


def metric_to_vector(metric: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] -> [B, 6] (G11, G22, G33, G12, G13, G23)."""
    return metric[:, VECTOR_ROWS, VECTOR_COLUMNS]


def metric_from_vector(vector: torch.Tensor) -> torch.Tensor:
    assert vector.shape[1:] == (6,)
    metric = torch.zeros(vector.shape[0], 3, 3, dtype=vector.dtype, device=vector.device)
    metric[:, VECTOR_ROWS, VECTOR_COLUMNS] = vector
    metric[:, VECTOR_COLUMNS, VECTOR_ROWS] = vector
    return metric


def _metric(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    cos_alpha: torch.Tensor,
    cos_beta: torch.Tensor,
    cos_gamma: torch.Tensor,
) -> torch.Tensor:
    """G_ij = a_i a_j cos(angle_ij) of edges [B] and cosines [B] -> [B, 3, 3]."""
    entries = [
        a * a, a * b * cos_gamma, a * c * cos_beta,
        a * b * cos_gamma, b * b, b * c * cos_alpha,
        a * c * cos_beta, b * c * cos_alpha, c * c,
    ]  # fmt: skip
    return torch.stack(entries, 1).view(-1, 3, 3)
