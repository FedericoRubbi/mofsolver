# edit.py
"""Proposals around the cells fitted to the Reflection Transformer's lists, refined and scored: the fitted cell plus M
random perturbations (--mode jitter) or M SDEdit samples of the Lattice DDPM (--mode sdedit) per list.

    python -m mofsolver.cli.predict.lattice.edit --mode sdedit --ckpt <weights> --t0 0.4 --m 8 --lists <lists.npz> \
        --split val --name lists_edited__val
"""

import argparse
import time

import numpy as np

from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.evaluation.metrics.lattice.candidate_scoring import CandidateScoring
from mofsolver.evaluation.metrics.lattice.evaluation_summary import EvaluationSummary
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable
from mofsolver.models.lattice_diffusion.proposals.cell_edits import MODES, CellEdits
from mofsolver.utils.parallel.worker_pool import WorkerPool


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--lists", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--m", type=int, default=8, help="proposals per list")
    parser.add_argument("--delta", type=float, default=0.02, help="jitter: relative edge perturbation")
    parser.add_argument("--t0", type=float, default=0.3, help="sdedit: noise level of the start")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--k-lists", type=int, default=16, help="sampled lists used besides the greedy one")
    parser.add_argument("--n", type=int, default=0, help="first n structures (0: all)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--name", required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    started = time.time()
    pool = WorkerPool(arguments.workers, TruthTable.activate, (arguments.split,))
    lists = ReflectionLists(arguments.lists)
    count = arguments.n or len(lists.ids)
    seeded = CellEdits.seeds(pool, lists, count, arguments.k_lists)
    print(f"prepared {time.time() - started:.0f}s", flush=True)
    edits = CellEdits(arguments.mode, arguments.m, arguments.delta, arguments.t0, arguments.steps, arguments.bs)
    candidates = edits.candidates(seeded, count, arguments.ckpt)  # (2theta, I, candidate) per structure
    if arguments.mode == "sdedit":
        print(f"sampled {time.time() - started:.0f}s", flush=True)
    jobs = [(lists.ids[i], candidates[i], False, True) for i in range(count) if candidates[i]]
    with pool:
        rows = pool.map(CandidateScoring.evaluate, jobs, chunksize=4)
    result = {"meta": vars(arguments), "n": len(rows), "n_cands_mean": float(np.mean([len(r["ref"]) for r in rows]))}
    result["sec"] = time.time() - started
    result.update(EvaluationSummary(arguments.split).summarise(rows, [row["sid"] for row in rows]))
    result["ref"]["any_lat_ok"] = 100.0 * float(np.mean([any(s["lat_ok"] for s in row["ref"]) for row in rows]))
    EvaluationSummary.write(arguments.name, result, rows)
    EvaluationSummary.report(result)
    print("any_lat_ok", round(result["ref"]["any_lat_ok"], 2), "cands/structure", round(result["n_cands_mean"], 1))


if __name__ == "__main__":
    main()
