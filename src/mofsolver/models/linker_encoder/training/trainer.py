# trainer.py
"""Contrastive pretraining loop of the linker encoder: AdamW, warm-up and cosine schedule, gradient clipping, EMA
weights."""

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import numpy as np
import torch

from mofsolver.models.linker_encoder.checkpoint import EncoderCheckpoint
from mofsolver.models.linker_encoder.contrastive_heads import ContrastiveHeads
from mofsolver.models.linker_encoder.geometry_encoder import GeometryEncoder
from mofsolver.models.linker_encoder.graph_encoder import GraphEncoder
from mofsolver.models.training.exponential_moving_average import ExponentialMovingAverage
from mofsolver.models.training.warmup_cosine_schedule import WarmupCosineSchedule

from .contrastive_objective import ContrastiveObjective
from .evaluation import EncoderEvaluation
from .linker_dataset import LinkerDataset

WARMUP_STEPS, FLOOR_RATIO = 500, 0.05
WEIGHT_DECAY, MAX_GRAD_NORM, EMA_DECAY = 1e-4, 1.0, 0.999
LOG_EVERY, PRINT_EVERY = 50, 500


class EncoderTraining:
    def __init__(
        self,
        dataset: LinkerDataset,
        rng: np.random.Generator,
        device: torch.device,
        learning_rate: float,
        steps: int,
        pair_budget: int,
    ) -> None:
        self.dataset = dataset
        self.rng = rng
        self.device = device
        self.steps = steps
        self.models = [GraphEncoder().to(device), GeometryEncoder().to(device), ContrastiveHeads().to(device)]
        self.parameters = [p for model in self.models for p in model.parameters()]
        self.averages = [ExponentialMovingAverage(model, EMA_DECAY) for model in self.models]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=learning_rate, weight_decay=WEIGHT_DECAY)
        self.schedule = WarmupCosineSchedule(learning_rate, WARMUP_STEPS, steps, FLOOR_RATIO)
        self.objective = ContrastiveObjective()
        self.evaluation = EncoderEvaluation(
            dataset, *(average.average for average in self.averages), rng, pair_budget, device
        )

    def checkpoint(self) -> EncoderCheckpoint:
        """The EMA weights."""
        return EncoderCheckpoint(*(average.average for average in self.averages))

    def step(self, ids: list[str], step: int) -> tuple[dict, dict]:
        """(metrics, loss terms) of one optimisation step."""
        batch = self.dataset.batch(ids, self.rng, mode="mixed", device=self.device)
        learning_rate = self.schedule.apply(self.optimizer, step)
        for model in self.models:
            model.train()
        loss, terms, details = self.objective(*self.models, batch)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, MAX_GRAD_NORM)
        self.optimizer.step()
        for average in self.averages:
            average.update()
        metrics = dict(
            step=step,
            loss=float(loss),
            grad_norm=float(grad_norm),
            lr=learning_rate,
            batch=len(ids),
            N=int(batch.mask.shape[1]),
            tau=details["temperature"],
        )
        return metrics, terms

    def train(
        self,
        batches: Iterator[list[str]],
        held_ids: list[str],
        train_ids: list[str],
        out: Path,
        eval_every: int,
        time_budget_hours: float,
        arguments: dict,
    ) -> int:
        """Runs the steps (or stops at the time budget); writes train.jsonl and encoder.pt into `out`. Returns the last
        step."""
        started = time.time()
        with open(out / "train.jsonl", "a") as log:
            for step in range(1, self.steps + 1):
                metrics, terms = self.step(next(batches), step)
                if step % LOG_EVERY == 0:
                    record = dict(metrics, elapsed=time.time() - started, **terms)
                    self._write(log, record, print_it=step % PRINT_EVERY == 0)
                if step % eval_every == 0 or step == self.steps:
                    retrieval = dict(
                        step=step,
                        held=self.evaluation.retrieval(held_ids),
                        train_subset=self.evaluation.retrieval(train_ids[:2000]),
                    )
                    self._write(log, retrieval, print_it=True)
                    self.checkpoint().save(out / "encoder.pt", step=step, args=arguments)
                if time.time() - started > time_budget_hours * 3600:
                    print(json.dumps(dict(stopped_at_step=step, reason="time_budget")), flush=True)
                    break
        self.checkpoint().save(out / "encoder.pt", step=step, args=arguments)
        return step

    @staticmethod
    def _write(log: TextIO, record: dict, print_it: bool) -> None:
        log.write(json.dumps(record) + "\n")
        log.flush()
        if print_it:
            print(json.dumps(record), flush=True)
