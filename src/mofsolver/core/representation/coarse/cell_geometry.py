# cell_geometry.py
"""The cell of a structure as the models read it: row-vector lattice matrices and invariant cell features."""

import numpy as np
import torch

Values = np.ndarray | torch.Tensor


def matrix_from_parameters(cell: Values) -> Values:
    """Row-vector lattice [..., 3, 3] of (a, b, c, alpha, beta, gamma) [..., 6] in degrees, a along x and b in the xy
    plane (NumPy or torch)."""
    library = torch if torch.is_tensor(cell) else np
    a, b, c = cell[..., 0], cell[..., 1], cell[..., 2]
    alpha, beta, gamma = [library.deg2rad(cell[..., i]) for i in (3, 4, 5)]
    cos_alpha, cos_beta, cos_gamma, sin_gamma = (
        library.cos(alpha),
        library.cos(beta),
        library.cos(gamma),
        library.sin(gamma),
    )
    cx = c * cos_beta
    cy = c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    cz2 = c**2 - cx**2 - cy**2
    cz = library.sqrt(np.clip(cz2, 1e-8, None) if library is np else torch.clamp(cz2, min=1e-8))
    zero = a * 0
    rows = [
        library.stack([a, zero, zero], -1),
        library.stack([b * cos_gamma, b * sin_gamma, zero], -1),
        library.stack([cx, cy, cz], -1),
    ]
    return library.stack(rows, -2)


def is_valid_cell(cell: np.ndarray) -> bool:
    """Edges above 1 A, angles strictly between 20 and 160 degrees, and a positive volume factor
    1 - cos^2 alpha - cos^2 beta - cos^2 gamma + 2 cos alpha cos beta cos gamma > 1e-4."""
    cell = np.asarray(cell, np.float64)
    if not np.isfinite(cell).all() or (cell[:3] <= 1.0).any() or (cell[3:] <= 20).any() or (cell[3:] >= 160).any():
        return False
    ca, cb, cg = np.cos(np.deg2rad(cell[3:]))
    return bool(1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg > 1e-4)


def cell_features(cell: torch.Tensor) -> torch.Tensor:
    """[..., 6] -> [..., 7]: ln(edge / 10 A), cosines of the angles, ln(volume / 1000 A^3)."""
    edges = torch.log(cell[..., :3].clamp(min=1.0) / 10.0)
    cosines = torch.cos(torch.deg2rad(cell[..., 3:]))
    volume = torch.log(torch.linalg.det(matrix_from_parameters(cell)).abs().clamp(min=1.0) / 1000.0)
    return torch.cat([edges, cosines, volume[..., None]], -1)
