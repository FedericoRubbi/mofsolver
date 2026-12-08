# trainer.py
"""Training loop of one diffusion model."""

import json
import math
import time
from pathlib import Path
from typing import IO

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from mofsolver.models.lattice_diffusion.checkpoint import DiffusionCheckpoint
from mofsolver.models.lattice_diffusion.proposal_model import ProposalModel
from mofsolver.models.training.precision import BF16
from mofsolver.utils.io.atomic_save import save_atomically

from .probe import DiffusionProbe
from .training_batches import TrainingBatches

BETAS = (0.9, 0.98)
MAX_GRADIENT_NORM = 1.0
LOG_EVERY, PRINT_EVERY = 200, 2000
PROBE_RATES = ("inv_hkl_rec", "inv_hkl_prec", "lat_ok", "inv_match10", "whole_list_inv")


class DiffusionTrainer:
    """AdamW, a linear warm-up then cosine decay of the learning rate, the gradient norm clipped at 1, bf16 autocast.
    Every probe_every steps the probe rates the model: the best rate of inverse-invariant recall is kept as best.pt,
    and last.pt holds everything needed to resume."""

    def __init__(
        self,
        model: ProposalModel,
        batches: TrainingBatches,
        probe: DiffusionProbe,
        config: dict,
        directory: Path,
        probe_every: int,
    ) -> None:
        self.model, self.batches, self.probe = model, batches, probe
        self.config, self.directory, self.probe_every = config, directory, probe_every
        self.run = None  # Weights & Biases run, if any
        self.optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["wd"], betas=BETAS)
        steps, warmup = config["steps"], max(1, int(config["warmup"] * config["steps"]))

        def factor(step: int) -> float:
            decay = min(1.0, max(0, step - warmup) / max(1, steps - warmup))
            return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * decay))

        self.schedule = LambdaLR(self.optimiser, factor)
        self.step, self.best, self.best_step = 0, -1.0, -1

    def resume(self) -> bool:
        """Continue from last.pt when it exists."""
        last = self.directory / "last.pt"
        if not last.exists():
            return False
        checkpoint = DiffusionCheckpoint.read(last, self.batches.split.device)
        self.model.load_state_dict(checkpoint["state"])
        self.optimiser.load_state_dict(checkpoint["opt"])
        self.schedule.load_state_dict(checkpoint["sched"])
        self.step, self.best, self.best_step = checkpoint["step"], checkpoint["best"], checkpoint["best_step"]
        torch.set_rng_state(checkpoint["rng_cpu"].cpu())
        torch.cuda.set_rng_state(checkpoint["rng_cuda"].cpu())
        return True

    def train(self) -> None:
        split, steps = self.batches.split, self.config["steps"]
        accumulated, started = {}, time.time()
        self.model.train()
        with open(self.directory / "metrics.jsonl", "a") as metrics:
            while self.step < steps:
                batch = self.batches.make(torch.randint(len(split), (self.config["bs"],), device=split.device))
                with torch.autocast(**BF16):
                    loss, info = self.model.loss(batch)
                self.optimiser.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRADIENT_NORM)
                self.optimiser.step()
                self.schedule.step()
                self.step += 1
                for key, value in {**info, "grad_norm": float(gradient_norm)}.items():
                    accumulated.setdefault(key, []).append(value)
                if self.step % LOG_EVERY == 0:
                    record = {f"train/{key}": float(np.nanmean(values)) for key, values in accumulated.items()}
                    seconds = (time.time() - started) / LOG_EVERY
                    record.update(lr=self.schedule.get_last_lr()[0], sec_per_step=seconds, step=self.step)
                    accumulated, started = {}, time.time()
                    self._log(record, metrics, self.step % PRINT_EVERY == 0)
                if self.step % self.probe_every == 0 or self.step == steps:
                    self._probe(metrics)
        result = {"best_probe_inv_hkl_rec": self.best, "best_step": self.best_step, "steps": steps, "cfg": self.config}
        (self.directory / "result.json").write_text(json.dumps(result, indent=1))
        if self.run:
            self.run.summary.update({"best_probe_inv_hkl_rec": self.best, "best_step": self.best_step})
            self.run.finish()

    def _probe(self, metrics: IO) -> None:
        started = time.time()
        rates, summary = self.probe.score(self.model)
        record = {"step": self.step, **{f"probe/{key}": rates[key] for key in PROBE_RATES}}
        record["probe/sec"] = time.time() - started
        oracle = f"oracle@{self.probe.count}"
        if oracle in summary:
            record["probe/oracle_inv_hkl_rec"] = summary[oracle]["inv_hkl_rec"]
        self._log(record, metrics, True)
        checkpoint = {"state": self.model.state_dict(), "cfg": self.config, "step": self.step, "probe": rates}
        if rates["inv_hkl_rec"] > self.best:
            self.best, self.best_step = rates["inv_hkl_rec"], self.step
            save_atomically(checkpoint, self.directory / "best.pt")
        checkpoint.update(opt=self.optimiser.state_dict(), sched=self.schedule.state_dict())
        checkpoint.update(best=self.best, best_step=self.best_step)
        checkpoint.update(rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state())
        save_atomically(checkpoint, self.directory / "last.pt")

    def _log(self, record: dict, metrics: IO, echo: bool) -> None:
        if self.run:
            self.run.log(record, step=self.step)
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()
        if echo:
            print(json.dumps(record), flush=True)
