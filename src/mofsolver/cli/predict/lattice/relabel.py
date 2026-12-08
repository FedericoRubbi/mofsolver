# relabel.py
"""Indexing MDLM as a re-labeller of the Reflection Transformer's lists: labels consistent with the fitted cell are
kept, the others masked and resampled; the labellings are refined and scored.

    python -m mofsolver.cli.predict.lattice.relabel --ckpt <weights> --lists <lists.npz> --split val \
        --name lists_relabelled__val
"""

import argparse
import time

import torch

from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.evaluation.metrics.lattice.candidate_scoring import CandidateScoring
from mofsolver.evaluation.metrics.lattice.evaluation_summary import EvaluationSummary
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable
from mofsolver.models.lattice_diffusion.checkpoint import DiffusionCheckpoint
from mofsolver.models.lattice_diffusion.proposals.relabellings import Relabellings
from mofsolver.utils.parallel.worker_pool import WorkerPool


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--lists", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--extra-mask", type=float, default=0.0, help="fraction of the kept labels masked as well")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=0, help="first n structures (0: all)")
    parser.add_argument("--k-lists", type=int, default=16, help="sampled lists used besides the greedy one")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--name", required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    started = time.time()
    pool = WorkerPool(arguments.workers, TruthTable.activate, (arguments.split,))
    device = torch.device("cuda")
    model, _ = DiffusionCheckpoint.load(arguments.ckpt, device)
    lists = ReflectionLists(arguments.lists)
    count = arguments.n or len(lists.ids)
    indexed = Relabellings.starts(pool, lists, count, arguments.k_lists, arguments.extra_mask)
    print(f"prepared {len(indexed)} lists {time.time() - started:.0f}s", flush=True)
    relabellings = Relabellings(model, arguments.steps, arguments.temp, arguments.bs)
    candidates, masked_fraction = relabellings.candidates(indexed, count)
    print(f"sampled {time.time() - started:.0f}s; mean fraction of peaks with a masked label {masked_fraction:.3f}")
    # each labelling is scored on its own list; one pool task per structure
    jobs = [(lists.ids[i], candidates[i], True, True) for i in range(count) if candidates[i]]
    with pool:
        rows = [row for row in pool.map(CandidateScoring.evaluate, jobs, chunksize=4) if row["raw"]]
    result = {"meta": vars(arguments), "n": len(rows), "sec": time.time() - started, "frac_masked": masked_fraction}
    result.update(EvaluationSummary(arguments.split).summarise(rows, [row["sid"] for row in rows]))
    print("wrote", EvaluationSummary.write(arguments.name, result, rows))
    EvaluationSummary.report(result)


if __name__ == "__main__":
    main()
