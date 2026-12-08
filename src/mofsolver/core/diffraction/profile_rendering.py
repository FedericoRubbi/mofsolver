# profile_rendering.py
"""Profiles rendered from reflections on the device: pseudo-Voigt peaks on the 3-30 degree grid of the datasets."""

import torch

from .bragg_geometry import TWO_THETA_MIN

GRID_POINTS, GRID_STEP = 1351, 0.02  # 3-30 degrees
FWHM, ETA = 0.155, 0.72  # degrees and Lorentzian fraction, calibrated against the Fair-MOF profiles
HALF_WINDOW = 128  # grid points rendered on either side of a peak
FWHM_TO_SIGMA = 2.3548200450309493
CHUNK = 1 << 20  # reflections rendered at a time


def pseudo_voigt(offset: torch.Tensor, fwhm: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """(1 - eta) exp(-d^2 / 2 sigma^2) + eta w^2 / (d^2 + w^2), w = fwhm / 2, at offsets d (degrees)."""
    half_width = 0.5 * fwhm
    gaussian = torch.exp(-0.5 * (offset / (fwhm / FWHM_TO_SIGMA)) ** 2)
    lorentzian = half_width * half_width / (offset * offset + half_width * half_width)
    return (1.0 - eta) * gaussian + eta * lorentzian


def normalise_rows(profiles: torch.Tensor) -> torch.Tensor:
    """Shifted to a minimum of 0 and scaled to a maximum of 1 per row, as the patterns of the datasets."""
    shifted = profiles - profiles.amin(1, keepdim=True)
    return shifted / shifted.amax(1, keepdim=True).clamp_min(1e-8)


def render(
    positions: torch.Tensor,
    intensities: torch.Tensor,
    counts: torch.Tensor,
    fwhm: torch.Tensor | None = None,
    eta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reflections [B, K] (2theta in degrees, relative intensity; entries beyond counts [B] are padding), peak width and
    shape [B, 1] -> normalised profiles [B, GRID_POINTS]. Only the live reflections are rendered, from a flat list."""
    size, width = positions.shape
    device = positions.device
    fwhm = torch.full((size, 1), FWHM, device=device) if fwhm is None else fwhm
    eta = torch.full((size, 1), ETA, device=device) if eta is None else eta
    assert counts.shape == (size,) and fwhm.shape == eta.shape == (size, 1)
    live = torch.arange(width, device=device)[None, :] < counts[:, None]
    live = live & (positions > TWO_THETA_MIN - 1.0) & (intensities > 0)
    rows, columns = live.nonzero(as_tuple=True)
    position, intensity = positions[rows, columns], intensities[rows, columns]  # [M]
    row_length = GRID_POINTS + 2 * HALF_WINDOW
    flat = torch.zeros(size * row_length, device=device)
    window = torch.arange(-HALF_WINDOW, HALF_WINDOW + 1, device=device)
    for start in range(0, len(position), CHUNK):
        part = slice(start, start + CHUNK)
        centre = ((position[part] - TWO_THETA_MIN) / GRID_STEP).round().clamp(-2 * GRID_POINTS, 2 * GRID_POINTS)
        points = centre[:, None] + window  # [m, W]
        offset = (points * GRID_STEP + TWO_THETA_MIN) - position[part, None]
        peaks = pseudo_voigt(offset, fwhm[rows[part], 0][:, None], eta[rows[part], 0][:, None]) * intensity[part, None]
        inside = (points >= -HALF_WINDOW) & (points < GRID_POINTS + HALF_WINDOW)  # the rest falls off the buffer
        index = rows[part, None] * row_length + (points + HALF_WINDOW).long().clamp(0, row_length - 1)
        flat.scatter_add_(0, index.reshape(-1), (peaks * inside).reshape(-1))
    return normalise_rows(flat.view(size, row_length)[:, HALF_WINDOW : HALF_WINDOW + GRID_POINTS])
