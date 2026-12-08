# reflection_transformer.py
"""Training of the Reflection Transformer; runs/<name>/{best,final_last,last}.pt, metrics.jsonl and result.json.

    python -m mofsolver.cli.train.reflection_transformer --size large --dropout 0.1 --cond-drop 0.25 --bs 48 \
        --epochs 600 --tag hmof [--init <weights>]
"""

import argparse
import json

import numpy as np
import torch

from mofsolver import paths
from mofsolver.core.representation.reflections.reflection_tokens import MAX_REFLECTIONS
from mofsolver.models.reflection_transformer.checkpoint import TransformerCheckpoint
from mofsolver.models.reflection_transformer.config import SIZES, TransformerConfig
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.evaluation.generated_lattice_metrics import generated_lattice_metrics
from mofsolver.models.reflection_transformer.model import ReflectionTransformer
from mofsolver.models.reflection_transformer.training.teacher_forced import teacher_forced
from mofsolver.models.reflection_transformer.training.trainer import VALIDATION_BATCH, TransformerTrainer
from mofsolver.models.training.precision import BF16


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="small", choices=list(SIZES))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cond-drop", type=float, default=0.25, help="probability of the null linker token")
    parser.add_argument("--label-smooth", type=float, default=0.0)
    parser.add_argument("--mag", type=float, default=1.0, help="magnitude of the cell perturbation (0: clean pairs)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aux-lattice", action="store_true", help="direct lattice head (ablation)")
    parser.add_argument("--no-lig", dest="use_lig", action="store_false", help="without the linker token")
    parser.add_argument("--lig-enc", default="tensor_tf", choices=["tensor_tf", "egnn"])
    parser.add_argument("--geom", default="stochastic", choices=["stochastic", "smiles_conf"])
    parser.add_argument("--geom-noise", type=float, default=0.10)
    parser.add_argument("--max-refl", type=int, default=MAX_REFLECTIONS)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-n", type=int, default=512, help="validation structures generated during training")
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--tag", default="", help="suffix of the run name")
    parser.add_argument("--train-set", default=paths.DATASET, choices=[paths.DATASET, "hfairmof", "hfairmof31"])
    parser.add_argument("--init", default="", help="weights to start from (fine-tuning)")
    parser.add_argument("--resume", action="store_true", help="continue runs/<name>/last.pt")
    parser.add_argument("--wandb-mode", choices=["disabled", "online", "offline"], default="disabled")
    parser.add_argument("--wandb-project", default="mofsolver")
    parser.add_argument("--wandb-notes", default="")
    options = parser.parse_args()
    options.d_model, options.enc_layers, options.dec_layers, options.heads, options.ffn_mult = SIZES[options.size]
    return options


def run_name(options: argparse.Namespace) -> str:
    parts = ["bragg", options.size]
    flags = [(options.dropout, f"do{options.dropout:g}"), (options.cond_drop, f"cd{options.cond_drop:g}")]
    flags += [(options.aux_lattice, "aux"), (not options.use_lig, "nolig"), (options.mag != 1.0, f"mag{options.mag:g}")]
    flags += [(options.seed, f"s{options.seed}"), (options.tag, options.tag)]
    return "__".join(parts + [label for condition, label in flags if condition])


def wandb_run(options: argparse.Namespace, name: str, trainer: TransformerTrainer, directory: object) -> object | None:
    if options.wandb_mode == "disabled":
        return None
    import wandb

    config = {**vars(options), "n_train": len(trainer.splits["train"]), "steps_per_epoch": trainer.steps_per_epoch}
    run = wandb.init(project=options.wandb_project, name=name, id=name, resume="allow", config=config,
                     notes=options.wandb_notes or None, dir=str(directory), mode=options.wandb_mode)  # fmt: skip
    run.define_metric("epoch")
    run.define_metric("*", step_metric="epoch")
    return run


def main() -> None:
    options = parse()
    name = run_name(options)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    directory = paths.lattice() / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    table = LinkerTable(torsions=options.geom == "stochastic")
    splits = {
        "train": PatternSplit("train", device, options.train_set),
        "val": PatternSplit("val", device, order_seed=0),
    }
    splits["test"] = PatternSplit("test", device)
    for split in (splits["val"], splits["test"]) + ((splits["train"],) if options.mag <= 0 else ()):
        split.render_clean()  # the clean training profiles are read only when nothing is perturbed
    sizes = ", ".join(f"{key} {len(split)}" for key, split in splits.items())
    memory = torch.cuda.memory_allocated() / 2**30
    print(f"[{name}] {sizes} ({options.train_set}), linkers {len(table)}, GPU {memory:.1f} GiB", flush=True)
    model = ReflectionTransformer(TransformerConfig.of(vars(options))).to(device)
    counts = model.parameter_counts()
    print(f"[{name}] params {counts}", flush=True)
    if options.init:
        model.load_state_dict(TransformerCheckpoint.read(options.init, device)["state"])
        print(f"[{name}] init from {options.init}", flush=True)
    trainer = TransformerTrainer(model, splits, table, options, directory)
    if options.resume and trainer.resume():
        print(f"[{name}] resumed at epoch {trainer.first_epoch}", flush=True)
    trainer.run = wandb_run(options, name, trainer, directory)
    trainer.train(name)
    torch.save({"state": model.state_dict(), "cfg": vars(options)}, directory / "final_last.pt")
    if trainer.best["state"] is not None:
        model.load_state_dict(trainer.best["state"])
    torch.save({"state": model.state_dict(), "cfg": vars(options)}, directory / "best.pt")
    result = {"name": name, "cfg": vars(options), "params": counts, "best_epoch": trainer.best["epoch"]}
    result.update(wall_s=round(trainer.seconds, 1), val=trainer.best["val"])
    for key, split in (("val_full", splits["val"]), ("test", splits["test"])):
        result[key] = generated_lattice_metrics(model, split, table, None, autocast=BF16)
    result["test_tf"] = teacher_forced(model, splits["test"], table, VALIDATION_BATCH)
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ("name", "best_epoch", "wall_s")}), flush=True)
    if trainer.run is not None:
        summary = {
            f"val_full/{k}": v
            for k, v in result["val_full"].items()
            if k in ("match_5", "match_10", "mae_len", "mae_ang")
        }
        trainer.run.summary.update({"best_epoch": result["best_epoch"], **summary})
        trainer.run.finish()
    print(json.dumps(result["test"]), flush=True)


if __name__ == "__main__":
    main()
