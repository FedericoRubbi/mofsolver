# trainer.py
"""Training loop of the Reflection Transformer: every step makes new consistent pairs (training_pair); every eval_every
epochs the teacher-forced validation loss and the lattice accuracy of generated lists on a fixed sample, which selects
the best state (match_10)."""

import json
import math
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LambdaLR

from mofsolver.core.representation.reflections.reflection_tokens import FIELDS
from mofsolver.models.reflection_transformer.checkpoint import TransformerCheckpoint
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.evaluation.generated_lattice_metrics import generated_lattice_metrics
from mofsolver.models.reflection_transformer.evaluation.lattice_accuracy import direct_lattice_loss
from mofsolver.models.reflection_transformer.model import ReflectionTransformer
from mofsolver.models.training.precision import BF16
from mofsolver.utils.io.atomic_save import save_atomically

from .sequence_loss import sequence_loss
from .teacher_forced import teacher_forced
from .training_pair import training_pair

WARMUP = 0.03  # fraction of the steps
VALIDATION_BATCH = 256


class TransformerTrainer:
    """AdamW, linear warm-up then cosine decay of the learning rate, gradient-norm clipping, bf16 autocast; last.pt
    after every validation holds everything needed to resume."""

    def __init__(
        self,
        model: ReflectionTransformer,
        splits: dict[str, PatternSplit],
        table: LinkerTable,
        options: object,
        directory: Path,
    ) -> None:
        """options: the training options (lr, wd, bs, epochs, ...), stored with every checkpoint."""
        self.model, self.splits, self.table, self.options, self.directory = model, splits, table, options, directory
        self.optimiser = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=options.wd)
        self.steps_per_epoch = max(1, math.ceil(len(splits["train"]) / options.bs))
        total = options.epochs * self.steps_per_epoch
        warmup = max(1, int(WARMUP * total))

        def factor(step: int) -> float:
            return (
                (step + 1) / warmup
                if step < warmup
                else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            )

        self.schedule = LambdaLR(self.optimiser, factor)
        self.best = {"score": -1.0, "epoch": -1, "state": None, "val": None}
        self.first_epoch, self.previous_seconds, self.run = 0, 0.0, None

    def resume(self) -> bool:
        last = self.directory / "last.pt"
        if not last.exists():
            return False
        checkpoint = TransformerCheckpoint.read(last, self.splits["train"].counts.device)
        self.model.load_state_dict(checkpoint["state"])
        self.optimiser.load_state_dict(checkpoint["opt"])
        self.schedule.load_state_dict(checkpoint["sched"])
        self.best, self.first_epoch, self.previous_seconds = (
            checkpoint["best"],
            checkpoint["epoch"] + 1,
            checkpoint["wall_s"],
        )
        torch.set_rng_state(checkpoint["rng_cpu"].cpu())
        torch.cuda.set_rng_state(checkpoint["rng_cuda"].cpu())
        return True

    def epoch(self) -> float:
        """One pass over the training split in random order; the mean loss."""
        options, split = self.options, self.splits["train"]
        self.model.train()
        order = torch.randperm(len(split), device=split.counts.device)
        loss_sum, seen = 0.0, 0
        for start in range(0, len(split), options.bs):
            indices = order[start : start + options.bs]
            batch = split.batch(indices)
            batch.profile, tokens, counts, batch.cells = training_pair(batch, options.mag, training=True)
            positions = int(counts.max().item()) * len(FIELDS) + 1
            with torch.autocast(**BF16):
                logits, lattice = self.model(batch, self.table, tokens, positions, training=True)
            logits = [x.float() for x in logits]
            loss, _ = sequence_loss(logits, tokens, counts, options.max_refl, label_smoothing=options.label_smooth)
            if lattice is not None:
                loss = loss + direct_lattice_loss(lattice.float(), batch.cells)
            self.optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), options.clip)
            self.optimiser.step()
            self.schedule.step()
            loss_sum += loss.item() * len(indices)
            seen += len(indices)
        return loss_sum / seen

    def validate(self, epoch: int) -> dict:
        validation = self.splits["val"]
        rates = teacher_forced(self.model, validation, self.table, VALIDATION_BATCH)
        rates |= generated_lattice_metrics(self.model, validation, self.table, self.options.eval_n, autocast=BF16)
        if rates["match_10"] > self.best["score"]:  # lists whose cell is within 10 %
            state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
            self.best = {"score": rates["match_10"], "epoch": epoch, "val": rates, "state": state}
        return rates

    def train(self, name: str) -> None:
        options, started = self.options, time.time() - self.previous_seconds
        with open(self.directory / "metrics.jsonl", "a" if self.first_epoch else "w") as history:
            for epoch in range(self.first_epoch, options.epochs):
                record = {"epoch": epoch, "train_loss": self.epoch(), "lr": self.schedule.get_last_lr()[0]}
                record["wall_s"] = round(time.time() - started, 1)
                if epoch % options.eval_every == options.eval_every - 1 or epoch == options.epochs - 1:
                    record["val"] = rates = self.validate(epoch)
                    summary = (
                        f"loss {record['train_loss']:.4f} val_loss {rates['loss']:.4f} match_10 {rates['match_10']:.2f}"
                    )
                    print(f"[{name}] ep {epoch} {summary} mae_len {rates['mae_len']:.3f} ({record['wall_s']:.0f}s)")
                history.write(json.dumps(record) + "\n")
                history.flush()
                self.log(record)
                if "val" in record:
                    self.save_last(epoch, time.time() - started)
        self.seconds = time.time() - started

    def save_last(self, epoch: int, seconds: float) -> None:
        checkpoint = {"state": self.model.state_dict(), "opt": self.optimiser.state_dict()}
        checkpoint.update(sched=self.schedule.state_dict(), best=self.best, epoch=epoch, wall_s=seconds)
        checkpoint.update(cfg=vars(self.options), rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state())
        save_atomically(checkpoint, self.directory / "last.pt")

    def log(self, record: dict) -> None:
        if self.run is None:
            return
        log = {"epoch": record["epoch"], "step": (record["epoch"] + 1) * self.steps_per_epoch}
        log |= {"train/loss": record["train_loss"], "train/lr": record["lr"], "wall_h": record["wall_s"] / 3600}
        if "val" in record:
            rates = record["val"]
            log.update({f"val/{key}": rates[key] for key in ("loss", "match_10", "match_5", "mae_len", "medae_len")})
            log["val/best_match_10"] = self.best["score"]
        self.run.log(log)
