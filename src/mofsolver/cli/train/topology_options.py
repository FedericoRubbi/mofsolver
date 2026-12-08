# topology_options.py
"""Command-line options shared by the two topology trainings."""

import argparse
from pathlib import Path

from mofsolver.models.topology.data.training_data import TrainingData

REGISTRIES = (
    "cache/registry_train.json,cache/registry_val.json,cache/registry_test.json,cache/hfairmof/registry_hfairmof.json"
)


def training_parser(description: str, train: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add = parser.add_argument
    add("--train", default=train, help="comma-separated files or globs")
    add("--out", required=True)
    add("--registries", default=REGISTRIES)
    add("--ligand-cache", default="cache/ligand_cache.npz")
    add("--init", help="warm start: model and moving average from this checkpoint")
    add("--resume")
    add("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    add("--warmup", type=int, default=2000)
    add("--lr-min-ratio", type=float, default=0.1)
    add("--time-budget-hours", type=float)
    for name, value in (("--dx", 256), ("--de", 128), ("--dy", 256), ("--heads", 8), ("--layers", 12)):
        add(name, type=int, default=value)
    add("--dropout", type=float, default=0.1)
    add("--geo-dropout", type=float, default=0.3, help="probability of dropping the conformer features of a block")
    add("--steps", type=int, default=120000)
    add("--batch-size", type=int, default=64)
    add("--pair-budget", type=int, default=80000)
    add("--T", type=int, default=500)
    add("--lr", type=float, default=2e-4)
    add("--weight-decay", type=float, default=1e-4)
    add("--ema", type=float, default=0.999)
    add("--w-aux", type=float, default=0.2, help="weight of the block-level metal-block pairs")
    add("--device", default="cuda")
    add("--seed", type=int, default=0)
    add("--residual-pool", default=None, help="predicted validation cells that perturb the true ones")
    add("--exclusions", default=None)
    add("--true-cell", action="store_true")
    add("--train-limit", type=int)
    add("--wandb-project", default="mofsolver")
    add("--wandb-mode", default="disabled", choices=["online", "offline", "disabled"])
    add("--checkpoint-every", type=int, default=5000)
    add("--log-every", type=int, default=100)
    return parser


def training_data(options: argparse.Namespace, donors: bool) -> TrainingData:
    """The training rows, registries and embeddings of the options; the residual pool unless --true-cell."""
    pool = None if options.true_cell else options.residual_pool
    return TrainingData(
        options.train, options.registries, options.ligand_cache, options.device, donors, options.train_limit, pool,
        options.exclusions,
    )  # fmt: skip


def wandb_run(options: argparse.Namespace, start_step: int) -> object | None:
    if options.wandb_mode == "disabled":
        return None
    import wandb

    config = {**vars(options), "start_step": start_step}
    return wandb.init(
        project=options.wandb_project, name=Path(options.out).name, config=config, mode=options.wandb_mode
    )
