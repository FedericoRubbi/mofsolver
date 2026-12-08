# cell_editor.py
"""Proposals around the cell fitted to a Reflection Transformer list: random perturbations of its parameters, or SDEdit
with the Lattice DDPM (the reduced cell noised to a time t0 and denoised again)."""

from collections.abc import Sequence

import numpy as np
import torch

from mofsolver.core.crystal.cell_metric import MAX_ANGLE, MIN_ANGLE, cell_from_metric, metric_from_cell
from mofsolver.models.training.precision import BF16

from ..lattice_ddpm import LatticeDDPM
from ..peak_batch import PeakBatch
from .cell_seed import CellSeed

ANGLE_SCALE = 100.0  # degrees per unit of relative edge perturbation


class CellEditor:
    @staticmethod
    def jittered(seed: CellSeed, count: int, delta: float, rng: np.random.Generator) -> list[np.ndarray]:
        """count G* with edges scaled by U(1 - delta, 1 + delta) and angles moved by U(-100 delta, 100 delta)
        degrees."""
        cell = cell_from_metric(np.linalg.inv(seed.reciprocal_metric))
        out = []
        for _ in range(count):
            perturbed = cell.copy()
            perturbed[:3] *= 1 + rng.uniform(-delta, delta, 3)
            perturbed[3:] = np.clip(perturbed[3:] + rng.uniform(-delta, delta, 3) * ANGLE_SCALE, MIN_ANGLE, MAX_ANGLE)
            out.append(np.linalg.inv(metric_from_cell(perturbed)))
        return out

    @staticmethod
    def sdedit(
        model: LatticeDDPM,
        seeds: Sequence[CellSeed],
        count: int,
        start: float,
        steps: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> list[np.ndarray]:
        """count draws of G* [B, 3, 3] for the seeds (one batch), each sampled from the reduced metric of its seed
        noised to `start`."""
        batch = PeakBatch.from_lists([s.two_theta for s in seeds], [s.intensity for s in seeds], device)
        initial = torch.as_tensor(np.stack([s.reduced_metric for s in seeds]), device=device)  # [B, 3, 3]
        draws = []
        for _ in range(count):
            with torch.no_grad(), torch.autocast(**BF16):
                metric = model.sample(batch, steps, generator, initial_metric=initial, start=start)
            draws.append(torch.linalg.inv(metric).cpu().numpy())
        return draws
