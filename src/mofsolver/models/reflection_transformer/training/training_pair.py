# training_pair.py
"""A consistent training pair: with magnitude m > 0 the cell is perturbed, the reflections follow and the profile is
rendered again; otherwise the clean profile and the structure's own list."""

import torch

from mofsolver.core.diffraction.profile_rendering import ETA, FWHM, render
from mofsolver.models.reflection_transformer.data.pattern_batch import PatternBatch

from .cell_perturbation import perturbed
from .reflection_targets import targets


def training_pair(
    batch: PatternBatch, magnitude: float, training: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(profile [B, 1351], target tokens [B, R, 6], counts [B], cells [B, 6])."""
    if not training or magnitude <= 0:
        positions, intensities, cells, profile = batch.positions, batch.intensities, batch.cells, batch.profile
    else:
        positions, intensities, cells = perturbed(batch.intensities, batch.hkl, batch.cells, magnitude)
        width = torch.full((len(positions), 1), FWHM, device=positions.device)
        shape = torch.full((len(positions), 1), ETA, device=positions.device)
        profile = render(positions, intensities, batch.counts, width, shape)
    tokens, counts = targets(positions, intensities, batch.hkl, batch.counts)
    return profile, tokens, counts, cells
