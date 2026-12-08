# write_lists.py
"""Reflection lists of a split: the greedy list and k samples (temperature 0.8) of every pattern.

    python -m mofsolver.cli.predict.lattice.write_lists --ckpt <weights> --split val --k 16 --seed 0 \
        --out <lists.npz>

GPU kernels of this model are not deterministic (two runs agree on about 93 % of the lists); torch's deterministic
algorithms (warn_only) make the output repeatable.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from mofsolver.core.representation.reflections.reflection_tokens import COLUMNS
from mofsolver.models.reflection_transformer.checkpoint import TransformerCheckpoint
from mofsolver.models.reflection_transformer.data.linker_table import LinkerTable
from mofsolver.models.reflection_transformer.data.pattern_split import PatternSplit
from mofsolver.models.reflection_transformer.list_generation import generate
from mofsolver.models.training.precision import BF16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--k", type=int, default=16, help="sampled lists per pattern")
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda")
    model, _ = TransformerCheckpoint.load(arguments.ckpt, device)
    table = LinkerTable(torsions=model.config.geom == "stochastic")
    split = PatternSplit(arguments.split, device)
    split.render_clean()
    count, records = len(split), model.config.max_refl
    greedy, greedy_counts = np.zeros((count, records, COLUMNS), np.int16), np.zeros(count, np.int16)
    sampled = np.zeros((arguments.k, count, records, COLUMNS), np.int16)
    sampled_counts = np.zeros((arguments.k, count), np.int16)
    started = time.time()
    for start in range(0, count, arguments.bs):
        indices = torch.arange(start, min(start + arguments.bs, count), device=device)
        rows = slice(start, start + len(indices))
        batch = split.batch(indices, with_sticks=False)
        tokens, lengths = generate(model, batch, table, records, greedy=True, autocast=BF16)
        greedy[rows], greedy_counts[rows] = tokens.cpu().numpy(), lengths.cpu().numpy()
        for sample in range(arguments.k):
            tokens, lengths = generate(
                model, batch, table, records, greedy=False, temperature=arguments.temp, autocast=BF16
            )
            sampled[sample, rows], sampled_counts[sample, rows] = tokens.cpu().numpy(), lengths.cpu().numpy()
        print(f"{start + len(indices)}/{count}  {time.time() - started:.0f}s", flush=True)
    Path(arguments.out).resolve().parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arguments.out, ids=np.array(split.ids), toks_greedy=greedy, n_greedy=greedy_counts, toks_samp=sampled,
        n_samp=sampled_counts, ckpt=arguments.ckpt, temp=arguments.temp, k=arguments.k,
    )  # fmt: skip
    print("wrote", arguments.out)


if __name__ == "__main__":
    main()
