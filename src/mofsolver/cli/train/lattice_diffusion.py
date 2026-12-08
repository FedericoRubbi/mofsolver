# lattice_diffusion.py
"""Training of the Lattice DDPM (--arm L) and of the Indexing MDLM (--arm D).

    python -m mofsolver.cli.train.lattice_diffusion --arm L --stage pre --pre-set hfairmof31 --name ddpm_pre \
        --steps 600000 --p-err 0
    python -m mofsolver.cli.train.lattice_diffusion --arm L --stage ft --name ddpm --steps 120000 --init <weights> \
        --errmodel <error_model.json>
"""

import argparse
import json

import numpy as np
import torch

from mofsolver import paths
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable
from mofsolver.models.lattice_diffusion.checkpoint import DiffusionCheckpoint
from mofsolver.models.lattice_diffusion.list_error_model import ListErrorModel
from mofsolver.models.lattice_diffusion.training.index_split import IndexSplit
from mofsolver.models.lattice_diffusion.training.probe import DiffusionProbe
from mofsolver.models.lattice_diffusion.training.trainer import DiffusionTrainer
from mofsolver.models.lattice_diffusion.training.training_batches import TrainingBatches
from mofsolver.utils.parallel.worker_pool import WorkerPool

PROBE_WORKERS = 12
CONFIG_KEYS = (
    "arm", "stage", "bs", "wd", "warmup", "d", "layers", "heads", "dropout", "p_err", "jitter", "errmodel", "init",
    "probe_n", "probe_k", "seed",
)  # fmt: skip
WANDB_NOTES = (
    "probe/inv_hkl_rec: % of true reflections (512 val structures, true lists) carrying a setting-invariant correct "
    "label; probe/lat_ok: % structures whose implied lattice is the true one (1 % metric agreement); D = 1 sample raw, "
    "L = K=4 FOM-reranked after index-and-refine."
)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=["D", "L"], required=True)
    parser.add_argument("--stage", choices=["pre", "ft"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=None, help="default: 150000 (pre), 60000 (ft)")
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None, help="default: 3e-4 (pre), 1e-4 (ft)")
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.02, help="fraction of the steps")
    parser.add_argument("--d", type=int, default=384, help="width")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--p-err", type=float, default=0.8, help="fraction of the batch with list errors")
    parser.add_argument("--jitter", type=float, default=1.0, help="magnitude of the cell perturbation")
    parser.add_argument("--errmodel", default=str(paths.lattice() / "error_model.json"))
    parser.add_argument("--init", default="", help="weights to start from")
    parser.add_argument("--probe-every", type=int, default=5000)
    parser.add_argument("--probe-n", type=int, default=512)
    parser.add_argument("--probe-k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pre-set", default="hfairmof", help="pretraining set: hfairmof (first round), hfairmof31")
    parser.add_argument("--wandb-mode", choices=["disabled", "online", "offline"], default="disabled")
    parser.add_argument("--wandb-project", default="mofsolver")
    return parser.parse_args()


def wandb_run(arguments: argparse.Namespace, config: dict) -> object | None:
    if arguments.wandb_mode == "disabled":
        return None
    import wandb

    identity = arguments.name.replace("/", "_")
    return wandb.init(
        project=arguments.wandb_project, name=arguments.name, id=identity, resume="allow", config=config,
        dir=str(paths.lattice()), mode=arguments.wandb_mode, notes=WANDB_NOTES,
    )  # fmt: skip


def main() -> None:
    arguments = parse()
    pretraining = arguments.stage == "pre"
    steps = arguments.steps or (150_000 if pretraining else 60_000)
    directory = paths.lattice() / "runs" / arguments.name
    directory.mkdir(parents=True, exist_ok=True)
    pool = WorkerPool(PROBE_WORKERS, TruthTable.activate, ("val",))
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda")
    train_set = arguments.pre_set if pretraining else paths.DATASET
    split, probe_split = IndexSplit(train_set, "train", device), IndexSplit(paths.DATASET, "val", device)
    probe_indices = np.random.default_rng(0).permutation(len(probe_split))[: arguments.probe_n]
    error_model = ListErrorModel(arguments.errmodel, device) if arguments.p_err > 0 else None
    config = {key: getattr(arguments, key) for key in CONFIG_KEYS}
    config.update(steps=steps, lr=arguments.lr or (3e-4 if pretraining else 1e-4), train_set=train_set)
    config.update(train_n=len(split), name=arguments.name)
    model = DiffusionCheckpoint.initial(arguments.init, arguments.arm, config, split.metric, split.device)
    batches = TrainingBatches(split, arguments.jitter, error_model, arguments.p_err)
    probe = DiffusionProbe(probe_split, probe_indices, pool, arguments.probe_k, arguments.arm)
    trainer = DiffusionTrainer(model, batches, probe, config, directory, arguments.probe_every)
    if trainer.resume():
        print(f"resumed at step {trainer.step}", flush=True)
    config["n_params"] = sum(parameter.numel() for parameter in model.parameters())
    (directory / "cfg.json").write_text(json.dumps(config, indent=1))
    print(json.dumps(config), flush=True)
    trainer.run = wandb_run(arguments, config)
    with pool:
        trainer.train()


if __name__ == "__main__":
    main()
