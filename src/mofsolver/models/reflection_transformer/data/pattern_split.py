# pattern_split.py
"""One split resident on the device: the sticks (stick/<dataset>_<split>.npz, or packed without padding in
<dataset>_<split>.ragged.npz), the linker slots (lig/<dataset>_<split>.npz) and the clean profiles rendered from
them."""

import numpy as np
import torch

from mofsolver import paths
from mofsolver.core.diffraction.profile_rendering import render

from .pattern_batch import PatternBatch

RENDER_BATCH = 2048


class PatternSplit:
    """A packed split (a training set of millions of structures) keeps only the live sticks; its rows are padded to the
    stored width per batch, with zeros as in the padded files. `order_seed` stores the structures in a random order."""

    def __init__(
        self, split: str, device: torch.device, dataset: str = paths.DATASET, order_seed: int | None = None
    ) -> None:
        stick_directory = paths.lattice() / "stick"
        packed_path = stick_directory / f"{dataset}_{split}.ragged.npz"
        self.packed = packed_path.exists()
        assert not (self.packed and order_seed is not None), "a packed split keeps its order"
        sticks = np.load(packed_path if self.packed else stick_directory / f"{dataset}_{split}.npz", allow_pickle=False)
        linkers = np.load(paths.lattice() / "lig" / f"{dataset}_{split}.npz", allow_pickle=False)
        ids = np.asarray(sticks["ids"])
        assert (ids == np.asarray(linkers["ids"])).all(), (
            f"{dataset}/{split}: stick and linker caches disagree on order"
        )
        order = (
            np.random.default_rng(order_seed).permutation(len(ids)) if order_seed is not None else np.arange(len(ids))
        )

        def tensor(values: np.ndarray, dtype: torch.dtype = torch.float32, per_structure: bool = True) -> torch.Tensor:
            values = np.asarray(values)[order] if per_structure else np.asarray(values)
            return torch.as_tensor(values, dtype=dtype, device=device)

        self.ids = [str(x) for x in ids[order]]
        self.atom_counts = np.asarray(sticks["n_atoms"])[order]
        self.counts, self.cells = tensor(sticks["st_n"], torch.long), tensor(sticks["lattice"])
        self.linker_ids, self.linker_counts = (
            tensor(linkers["lig_ids"], torch.long),
            tensor(linkers["n_lig"], torch.long),
        )
        if self.packed:
            self.offsets = tensor(sticks["off"], torch.long)  # start of every structure in the flat arrays
            self.width = int(sticks["width"])  # the padded width of the model's inputs (640)
        padded = not self.packed
        self.positions = tensor(sticks["st_p"], per_structure=padded)  # [N, K], or [S] when packed
        self.intensities = tensor(sticks["st_v"], per_structure=padded)
        self.hkl = tensor(sticks["st_h"], torch.int16, per_structure=padded)  # cast to long per batch
        self.profiles = None

    def __len__(self) -> int:
        return len(self.counts)

    def sticks(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(2theta, I, hkl) [B, K] of the structures, zero-padded."""
        if not self.packed:
            return self.positions[indices], self.intensities[indices], self.hkl[indices]
        column = torch.arange(self.width, device=indices.device)[None, :]
        live = column < self.counts[indices][:, None]
        flat = (self.offsets[indices][:, None] + column).clamp(max=len(self.positions) - 1)  # [B, K]
        positions = torch.where(live, self.positions[flat], 0.0)
        intensities = torch.where(live, self.intensities[flat], 0.0)
        return positions, intensities, torch.where(live[..., None], self.hkl[flat], 0)

    def batch(self, indices: torch.Tensor, with_sticks: bool = True) -> PatternBatch:
        profile = self.profiles[indices] if self.profiles is not None else None
        batch = PatternBatch(profile, self.linker_ids[indices], self.linker_counts[indices])
        if with_sticks:
            batch.positions, batch.intensities, hkl = self.sticks(indices)
            batch.hkl, batch.counts, batch.cells = hkl.long(), self.counts[indices], self.cells[indices]
        return batch

    def render_clean(self) -> None:
        """The profiles of the stored sticks (padded splits only)."""
        assert not self.packed
        parts = [
            render(
                self.positions[s : s + RENDER_BATCH],
                self.intensities[s : s + RENDER_BATCH],
                self.counts[s : s + RENDER_BATCH],
            )
            for s in range(0, len(self), RENDER_BATCH)
        ]
        self.profiles = torch.cat(parts)
