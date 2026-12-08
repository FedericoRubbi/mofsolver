# sample_released.py
"""Sampling of the checkpoints of XtalNet released for hMOF-100 and hMOF-400 on a test split; `--idx-file` (JSON with a
list `new`) selects positions of the split, otherwise --n positions drawn with --seed.

    python -m mofsolver.cli.baselines.xtalnet.sample_released --set hmof_100 --out <dump.pt> [--k 20] [--torch-seed 42]
"""

import argparse
from pathlib import Path

from mofsolver.baselines.xtalnet.sampling import (
    CKPTS,
    HMOF_ELEMENTS,
    HPARAMS,
    TEST_LMDB,
    load_pair,
    sample_all,
    save_dump,
)
from mofsolver.baselines.xtalnet.target_positions import TargetPositions


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=sorted(TEST_LMDB), required=True, help="test split to sample")
    parser.add_argument("--weights", choices=("hmof_100", "hmof_400"), default=None, help="default: --set")
    parser.add_argument("--in-vocab", action="store_true", help="only structures of the elements of the weights")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0, help="picks the test structures")
    parser.add_argument("--torch-seed", type=int, default=42, help="sampling noise (42 = the original runs)")
    parser.add_argument("--step-lr", type=float, default=1e-5)
    parser.add_argument("--idx-file", default=None, help="JSON with a list `new` of dataset positions to sample")
    parser.add_argument("--out", type=lambda path: Path(path).resolve(), required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    from pytorch_lightning import seed_everything
    from torch.utils.data import Subset
    from torch_geometric.loader import DataLoader
    from xtalnet.pl_data.dataset import CrystMOFLMDBDataset

    seed_everything(arguments.torch_seed)
    weights = arguments.weights = arguments.weights or arguments.set
    ccsg, cpcp = (CKPTS / weights / stage / f"{weights}_{stage.lower()}.ckpt" for stage in ("CCSG", "CPCP"))
    models = load_pair(ccsg, HPARAMS / "CCSG", cpcp, HPARAMS / "CPCP")
    data_path = str(TEST_LMDB[arguments.set])
    dataset = CrystMOFLMDBDataset(name="test", path=data_path, use_pxrd=True, is_training=False)
    chosen, known = TargetPositions.chosen(dataset, arguments.n, arguments.seed, arguments.in_vocab, arguments.idx_file)
    if known is not None:
        print(f"[vocab] {known}/{len(dataset)} structures use only hMOF elements", flush=True)
    loader = DataLoader(Subset(dataset, chosen.tolist()), batch_size=arguments.batch, shuffle=False, num_workers=4)
    print(
        f"[data] {arguments.set} test: {len(dataset)} structures <= 400 atoms; sampling {len(chosen)} x "
        f"K={arguments.k}",
        flush=True,
    )
    header = {"format": "xtalnet-samples-v1", "arm": f"released {arguments.set}", "ckpt": str(ccsg)}
    header |= {"cpcp_ckpt": str(cpcp), "data_path": data_path, "split": "test"}
    extra = {"k": arguments.k, "seed": arguments.seed, "step_lr": arguments.step_lr, "weights": weights}
    extra |= {"in_vocab": arguments.in_vocab, "vocab": sorted(HMOF_ELEMENTS) if arguments.in_vocab else None}

    def save(records: list, started: float, partial: bool) -> None:
        save_dump(header, extra, records, started, partial, arguments.out)

    settings = {"k": arguments.k, "step_lr": arguments.step_lr, "with_target": False}
    sample_all(loader, dataset, models, settings, len(chosen), save)


if __name__ == "__main__":
    main()
