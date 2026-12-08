# trainer.py
"""Training loop shared by Topology MiDi and the sequential model: batches cut under a pair budget, AdamW with linear
warm-up and cosine decay to lr_min_ratio, gradient norm clipped at 1, an exponential moving average of the weights,
and checkpoints every checkpoint_every steps (checkpoint_<step>.pt without, last.pt with the optimiser)."""

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch

from mofsolver.models.topology.checkpoint import TopologyCheckpoint
from mofsolver.models.topology.data.training_data import TrainingData
from mofsolver.models.training.exponential_moving_average import ExponentialMovingAverage
from mofsolver.models.training.warmup_cosine_schedule import WarmupCosineSchedule

EMPTY_CACHE_EVERY = 50


def budget_batches(
    rows: list[dict], pair_budget: int, batch_size: int, rng: np.random.Generator, cost: Callable
) -> Iterator[list[dict]]:
    """Rows in random order, cut into batches whose size times the largest cost stays under the pair budget."""
    batch, largest = [], 0
    for i in rng.permutation(len(rows)):
        own = cost(rows[i])
        biggest = max(largest, own)
        if batch and ((len(batch) + 1) * biggest > pair_budget or len(batch) >= batch_size):
            yield [rows[j] for j in batch]
            batch, biggest = [], own
        batch.append(i)
        largest = biggest
    if batch:
        yield [rows[j] for j in batch]


class TopologyTrainer:
    """step(batch, rng) of the model's arm returns (loss, info)."""

    def __init__(
        self, model: torch.nn.Module, data: TrainingData, options: object, cost: Callable, collate: Callable
    ) -> None:
        """options: the training options (lr, steps, warmup, ...), stored with every checkpoint."""
        self.model, self.data, self.options, self.cost, self.collate = model, data, options, cost, collate
        self.ema = ExponentialMovingAverage(model, options.ema)
        self.optimiser = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=options.weight_decay)
        self.schedule = WarmupCosineSchedule(
            options.lr, options.warmup, options.steps, options.lr_min_ratio, options.lr_schedule == "constant"
        )
        self.start, self.directory = 0, Path(options.out)
        if options.init:
            checkpoint = TopologyCheckpoint.read(options.init, options.device)
            self.model.load_state_dict(checkpoint["model"])
            self.ema.average.load_state_dict(checkpoint["ema"])
            print("warm start from", options.init, "step", checkpoint["step"], flush=True)
        if options.resume:
            checkpoint = TopologyCheckpoint.read(options.resume, options.device)
            self.model.load_state_dict(checkpoint["model"])
            self.ema.average.load_state_dict(checkpoint["ema"])
            self.optimiser.load_state_dict(checkpoint["optimizer"])
            self.start = checkpoint["step"]

    def batches(self) -> Iterator:
        """Endless batches; a resumed run does not replay the batches of the first one."""
        rng = np.random.default_rng(self.options.seed + self.start)
        while True:
            batches = budget_batches(self.data.rows, self.options.pair_budget, self.options.batch_size, rng, self.cost)
            for rows in batches:
                yield self.collate(rows).to(self.options.device)

    def save(self, step: int, name: str, with_optimiser: bool = True) -> None:
        weights = {"w_ord": self.data.weights[0], "w_mb": self.data.weights[1], "w_chan": self.data.weights[2]}
        payload = {
            "model": self.model.state_dict(),
            "ema": self.ema.average.state_dict(),
            "step": step,
            "args": vars(self.options),
            **weights,
        }
        if with_optimiser:
            payload["optimizer"] = self.optimiser.state_dict()
        torch.save(payload, self.directory / name)

    def train(self, step_function: Callable, run: object | None = None) -> None:
        options = self.options
        batches, rng, started, step = self.batches(), np.random.default_rng(options.seed), time.time(), self.start
        with open(self.directory / "train.jsonl", "a") as log:
            for step in range(self.start + 1, options.steps + 1):
                batch = next(batches)
                if self.data.pool is not None:
                    batch.cells = self.data.pool.perturb_batch(batch.true_cells, rng)
                learning_rate = self.schedule.apply(self.optimiser, step)
                loss, info = step_function(batch)
                self.optimiser.zero_grad()
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimiser.step()
                self.ema.update()
                if step % options.log_every == 0:
                    event = {
                        "step": step,
                        "loss": float(loss),
                        "grad_norm": float(gradient_norm),
                        "elapsed": time.time() - started,
                    }
                    event |= {"lr": learning_rate, "batch": len(batch.rows), **info}
                    log.write(json.dumps(event) + "\n")
                    log.flush()
                    if run:
                        run.log(event, step=step)
                    if step % (options.log_every * 10) == 0:
                        print(json.dumps(event), flush=True)
                if step % EMPTY_CACHE_EVERY == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()  # release cached memory for an evaluation that may follow
                if step % options.checkpoint_every == 0:
                    self.save(step, f"checkpoint_{step}.pt", with_optimiser=False)
                    self.save(step, "last.pt")
                if options.time_budget_hours and time.time() - started > options.time_budget_hours * 3600:
                    print(json.dumps({"stopped_at_step": step, "reason": "time_budget"}), flush=True)
                    break
        self.save(step, "final.pt")
