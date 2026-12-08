# linker_encoder.py
"""Contrastive pretraining of the linker encoder (30,000 steps), with retrieval, probes and an invariance check at the
end.

python -m mofsolver.cli.train.linker_encoder --registries registry_train.json --rows train.npy \\
    --conformers conformers.npz
--out <dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.models.linker_encoder.embedding_writer import EmbeddingWriter
from mofsolver.models.linker_encoder.training.linker_dataset import LinkerDataset
from mofsolver.models.linker_encoder.training.occurrences import occurrences
from mofsolver.models.linker_encoder.training.report import HELD_OUT_EVALUATION, EncoderReport
from mofsolver.models.linker_encoder.training.trainer import EncoderTraining
from mofsolver.models.training.size_bucket_sampler import SizeBucketSampler


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registries", required=True)
    parser.add_argument("--rows", required=True, help="coarse rows with block_xyz (glob patterns, comma-separated)")
    parser.add_argument("--conformers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--pair-budget", type=int, default=300000)
    parser.add_argument("--max-batch", type=int, default=384)
    parser.add_argument("--occ-cap", type=int, default=64, help="in-crystal occurrences kept per type")
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held-out", type=float, default=0.1)
    parser.add_argument("--cache-out", default=None, help="write the frozen embeddings with the final EMA encoder")
    parser.add_argument("--time-budget-hours", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry = LinkerRegistry.load_merged(args.registries.split(","))
    occurrence_table = occurrences(args.rows, args.occ_cap)
    conformers = ConformerTable.load([path for path in args.conformers.split(",") if path])
    has_conformers = {identity for identity in conformers.entries if conformers.coordinates(identity) is not None}
    dataset = LinkerDataset(registry, occurrence_table, conformers)
    train_ids, held_ids = LinkerDataset.held_out_split(dataset.ids, args.held_out)
    train_ids = [i for i in train_ids if i in occurrence_table or i in has_conformers]
    held_evaluation = [i for i in held_ids if i in occurrence_table][:HELD_OUT_EVALUATION]
    print(
        json.dumps(
            dict(
                types=len(dataset.ids),
                with_occurrences=len(occurrence_table),
                with_conformers=len(has_conformers),
                train_types=len(train_ids),
                held_out_eval=len(held_evaluation),
            )
        ),
        flush=True,
    )
    training = EncoderTraining(dataset, rng, device, args.lr, args.steps, args.pair_budget)
    print(json.dumps(dict(n_params=sum(p.numel() for p in training.parameters))), flush=True)
    batches = SizeBucketSampler(dataset.n_heavy, train_ids, rng, args.pair_budget, args.max_batch)
    final_step = training.train(
        batches, held_evaluation, train_ids, out, args.eval_every, args.time_budget_hours, vars(args)
    )
    report = EncoderReport(registry, conformers, has_conformers).report(
        training, final_step, train_ids, held_ids, held_evaluation
    )
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if args.cache_out:
        writer = EmbeddingWriter(*(average.average for average in training.averages[:2]), device=args.device)
        print(
            json.dumps(writer.write(LinkerDataset(registry, occurrence_table, conformers), args.cache_out)), flush=True
        )


if __name__ == "__main__":
    main()
