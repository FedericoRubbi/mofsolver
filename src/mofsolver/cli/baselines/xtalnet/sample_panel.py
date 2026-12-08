# sample_panel.py
"""Sampling of a retrained XtalNet on a benchmark panel; with --budget the targets are sorted by size (largest first)
and packed into batches of sum(N^2) <= budget, at most --batch structures (batching only: every structure is sampled
independently).

    python -m mofsolver.cli.baselines.xtalnet.sample_panel --ccsg-ckpt <ckpt> --cpcp-ckpt <ckpt> --data-lmdb <lmdb>
        --panel <panel.json> --out <dump.pt> [--k 20] [--budget N]
"""

import argparse
from pathlib import Path

import numpy as np

from mofsolver.baselines.xtalnet.sampling import load_pair, sample_all, save_dump
from mofsolver.baselines.xtalnet.target_positions import TargetPositions
from mofsolver.models.training.budget import budget_batches


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="panel", help="label only")
    parser.add_argument("--ccsg-ckpt", type=Path, required=True)
    parser.add_argument("--cpcp-ckpt", type=Path, required=True)
    parser.add_argument("--data-lmdb", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--weights", choices=("hmof_100", "hmof_400"), default=None, help="label only")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="label only")
    parser.add_argument("--torch-seed", type=int, default=42, help="sampling noise (42 = the original runs)")
    parser.add_argument("--step-lr", type=float, default=1e-5)
    parser.add_argument("--out", type=lambda path: Path(path).resolve(), required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    from pytorch_lightning import seed_everything
    from torch.utils.data import Subset
    from torch_geometric.loader import DataLoader
    from xtalnet.pl_data.dataset import CrystMOFLMDBDataset

    seed_everything(arguments.torch_seed)
    ccsg, cpcp = arguments.ccsg_ckpt, arguments.cpcp_ckpt
    models = load_pair(ccsg, ccsg.parent, cpcp, cpcp.parent)
    dataset = CrystMOFLMDBDataset(name="test", path=arguments.data_lmdb, use_pxrd=True, is_training=False)
    chosen, missing = TargetPositions.of_panel(dataset, arguments.panel)
    if missing:
        print(f"[data] {len(missing)} panel targets not in the LMDB: {missing[:5]}", flush=True)
    subset = Subset(dataset, chosen.tolist())
    if arguments.budget > 0:
        atoms = np.array([int(dataset.cached_data[i]["atoms_num"]) for i in chosen])  # [T]
        largest_first = np.argsort(-atoms, kind="stable")
        batches = budget_batches(atoms, largest_first, arguments.batch, arguments.budget)
        loader = DataLoader(subset, batch_sampler=batches, num_workers=4)
        print(f"[data] budget {arguments.budget}: {len(batches)} batches", flush=True)
    else:
        loader = DataLoader(subset, batch_size=arguments.batch, shuffle=False, num_workers=4)
    print(
        f"[data] {arguments.set} test: {len(dataset)} structures <= 400 atoms; sampling {len(chosen)} x "
        f"K={arguments.k}",
        flush=True,
    )
    header = {"format": "xtalnet-samples-v1", "arm": f"panel {arguments.set}", "ckpt": str(ccsg)}
    header |= {"cpcp_ckpt": str(cpcp), "data_path": arguments.data_lmdb, "split": "test"}
    extra = {"k": arguments.k, "seed": arguments.seed, "step_lr": arguments.step_lr, "weights": arguments.weights}
    extra["panel"] = arguments.panel

    def save(records: list, started: float, partial: bool) -> None:
        save_dump(header, extra, records, started, partial, arguments.out)

    settings = {"k": arguments.k, "step_lr": arguments.step_lr, "with_target": True}
    sample_all(loader, dataset, models, settings, len(chosen), save)


if __name__ == "__main__":
    main()
