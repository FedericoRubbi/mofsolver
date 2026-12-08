# memory_profile.py
"""Peak GPU memory of every training step of PXRDGen, appended as "step sumN2 peak_GiB unix_time" to a file
(MOFSOLVER_MEMPROF), for the fit of the edge budget and the step rate."""

import time

import lightning
import torch


class MemoryProfile(lightning.Callback):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.path, self.cost = path, 0

    def on_train_batch_start(self, trainer: object, pl_module: object, batch: object, batch_idx: int) -> None:
        torch.cuda.reset_peak_memory_stats()
        self.cost = int((batch.num_atoms.double() ** 2).sum())

    def on_train_batch_end(
        self, trainer: object, pl_module: object, outputs: object, batch: object, batch_idx: int
    ) -> None:
        peak = torch.cuda.max_memory_allocated() / 2**30
        with open(self.path, "a") as handle:
            handle.write(f"{trainer.global_step} {self.cost} {peak:.3f} {time.time():.3f}\n")
