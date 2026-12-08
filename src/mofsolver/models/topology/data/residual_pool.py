# residual_pool.py
"""Errors of the predicted cells on out-of-sample validation structures (edge ratios and angle offsets), which perturb
the true cell in training so that the cells seen in training are as wrong as those at test time."""

from collections.abc import Collection
from pathlib import Path

import numpy as np
import torch

from mofsolver.core.representation.coarse.cell_geometry import is_valid_cell

TRIES = 10


class ResidualPool:
    """The six errors of one structure are drawn together, which keeps the correlation of the failures of a fit."""

    def __init__(self, path: str | Path, exclude_ids: Collection[str] = ()) -> None:
        stored = np.load(path, allow_pickle=True)
        ids, excluded = [str(i) for i in stored["ids"]], set(exclude_ids)
        keep = np.array([(i not in excluded) and np.isfinite(stored["pred"][k]).all() for k, i in enumerate(ids)])
        predicted, true = np.asarray(stored["pred"], np.float64)[keep], np.asarray(stored["gt"], np.float64)[keep]
        valid = np.array([is_valid_cell(p) for p in predicted])
        self.ratio = predicted[valid, :3] / true[valid, :3]
        self.offset = predicted[valid, 3:] - true[valid, 3:]
        self.size = int(valid.sum())
        self.audit = {
            "source": str(path),
            "n_total": len(ids),
            "n_excluded": int((~keep).sum()),
            "n_invalid": int((~valid).sum()),
        }
        self.audit["n_used"] = self.size

    def perturb(self, cell: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The cell with a drawn error, or unchanged when TRIES draws give no valid cell."""
        cell = np.asarray(cell, np.float64)
        for _ in range(TRIES):
            k = rng.integers(self.size)
            perturbed = np.concatenate([cell[:3] * self.ratio[k], cell[3:] + self.offset[k]])
            if is_valid_cell(perturbed):
                return perturbed.astype(np.float32)
        return cell.astype(np.float32)

    def perturb_batch(self, cells: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        return torch.stack([torch.from_numpy(self.perturb(c, rng)) for c in cells.cpu().numpy()]).to(cells.device)
