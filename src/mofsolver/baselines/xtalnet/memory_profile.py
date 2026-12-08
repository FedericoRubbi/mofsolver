# memory_profile.py
"""Peak GPU memory of every training step of XtalNet, appended as "batch sumN2 peak_GiB" to a file (MOFSOLVER_MEMPROF)
for the fit of the edge budget (baselines.fit_budget)."""

import numpy as np
import torch
from pytorch_lightning import Callback


class MemoryProfile(Callback):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def on_train_batch_start(self, trainer: object, pl_module: object, batch: object, batch_idx: int) -> None:
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(
        self, trainer: object, pl_module: object, outputs: object, batch: object, batch_idx: int
    ) -> None:
        atoms = batch.num_atoms.detach().cpu().numpy().astype(np.int64)  # [B]
        with open(self.path, "a") as handle:
            handle.write(f"{batch_idx} {int((atoms**2).sum())} {torch.cuda.max_memory_allocated() / 2**30:.3f}\n")
