# reflection_transformer.py
"""Lattice accuracy of a Reflection Transformer on a split (greedy list and k reranked samples), list quality, and the
accuracy by linker novelty and by subset; <out-dir>/<name>.json and the predicted cells pred__<name>.npz.

    python -m mofsolver.cli.evaluate.reflection_transformer --ckpt <weights> --split test --k 16
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mofsolver import paths
from mofsolver.evaluation.metrics.lattice.linker_novelty import ALL_SEEN, NONE_SEEN, SOME_SEEN, linker_novelty
from mofsolver.models.reflection_transformer.checkpoint import TransformerCheckpoint
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.evaluation.generated_lattice_metrics import generated_lattice_metrics
from mofsolver.models.reflection_transformer.evaluation.lattice_accuracy import by_subset
from mofsolver.models.reflection_transformer.evaluation.list_quality import list_quality
from mofsolver.models.training.precision import BF16

SMALL_ATOMS, LARGE_ATOMS = 256, 400


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--k", type=int, default=16, help="sampled lists per pattern, reranked by profile agreement")
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default=None, help="default: the checkpoint's directory")
    parser.add_argument("--name", default=None, help="default: final__<split>")
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    out_dir = Path(arguments.out_dir or Path(arguments.ckpt).resolve().parent)
    stem = arguments.name or f"final__{arguments.split}"
    device = torch.device("cuda")
    model, checkpoint = TransformerCheckpoint.load(arguments.ckpt, device)
    table = LinkerTable(torsions=model.config.geom == "stochastic")
    split = PatternSplit(arguments.split, device)
    split.render_clean()
    parameters = sum(p.numel() for p in model.parameters())
    out = {
        "ckpt": Path(arguments.ckpt).name,
        "split": arguments.split,
        "n_params": parameters,
        "cfg": checkpoint["cfg"],
    }
    sampling = {"samples": arguments.k, "temperature": arguments.temp, "top_k": arguments.top_k}
    rates = generated_lattice_metrics(model, split, table, None, autocast=BF16, predictions=True, **sampling)
    predicted, lengths, reranked = rates.pop("_pred"), rates.pop("_n_refl"), rates.pop("_pred_rr", None)
    out["lattice"], out["list"] = rates, list_quality(model, split, table, BF16)
    true = split.cells.cpu().numpy()
    slots = paths.lattice() / "lig"
    training_slots = np.load(slots / f"{paths.DATASET}_train.npz", allow_pickle=False)
    stratum, exact = linker_novelty(
        training_slots, np.load(slots / f"{paths.DATASET}_{arguments.split}.npz", allow_pickle=False)
    )
    strata = {
        "novel": stratum == NONE_SEEN,
        "partial": stratum == SOME_SEEN,
        "seen_all": stratum == ALL_SEEN,
        "exact_set": exact,
    }
    out["by_novelty"] = by_subset(strata, predicted, true, None)
    exclusions = json.loads((paths.lattice() / "exclusions.json").read_text())
    seen = set(exclusions[arguments.split]["filenames"]) if arguments.split in exclusions else set()
    unseen = np.array([identity not in seen for identity in split.ids])
    atoms = split.atom_counts
    subsets = {"unseen_by_v2_model": unseen, "atoms_le_256": atoms <= SMALL_ATOMS, "atoms_le_400": atoms <= LARGE_ATOMS}
    out["by_subset"] = by_subset(subsets | {"atoms_gt_400": atoms > LARGE_ATOMS}, predicted, true, reranked)
    np.savez(
        out_dir / f"pred__{stem}.npz", ids=np.array(split.ids), pred=predicted, gt=true, n_refl=lengths, n_atoms=atoms,
        unseen_by_v2_model=unseen, **({"pred_rr": reranked} if reranked is not None else {}),
    )  # fmt: skip
    destination = out_dir / f"{stem}.json"
    destination.write_text(json.dumps(out, indent=2))
    print(json.dumps({key: value for key, value in out["lattice"].items() if not key.startswith("_")}, indent=2))
    print("wrote", destination)


if __name__ == "__main__":
    main()
