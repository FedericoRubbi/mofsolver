# pool_rows.py
"""Refine and score the Reflection Transformer's lists (--baseline), or the proposals of a diffusion model from the true
peaks or from the peaks of the greedy or of the sampled lists (--input true|greedy|samples).

    python -m mofsolver.cli.predict.lattice.pool_rows --baseline --lists <lists.npz> --split val --name lists__val
    python -m mofsolver.cli.predict.lattice.pool_rows --ckpt <weights> --input greedy --lists <lists.npz> --k 16 \
        --split val --name ddpm_alone__val
"""

import argparse
import time

import numpy as np
import torch

from mofsolver import paths
from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.evaluation.metrics.lattice.candidate_scoring import CandidateScoring
from mofsolver.evaluation.metrics.lattice.evaluation_summary import EvaluationSummary
from mofsolver.evaluation.metrics.lattice.truth_table import TruthTable
from mofsolver.models.lattice_diffusion.checkpoint import DiffusionCheckpoint
from mofsolver.models.lattice_diffusion.proposals.list_proposals import INPUTS, ListProposals
from mofsolver.utils.parallel.worker_pool import WorkerPool


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--baseline", action="store_true", help="score the Reflection Transformer's own lists")
    parser.add_argument("--input", choices=INPUTS, default="true")
    parser.add_argument("--lists", default="")
    parser.add_argument("--split", default="val")
    parser.add_argument("--k", type=int, default=16, help="proposals per input list")
    parser.add_argument("--steps", type=int, default=0, help="sampling steps (0: the model's default)")
    parser.add_argument("--n", type=int, default=0, help="first n structures (0: all)")
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--name", required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    started = time.time()
    pool = WorkerPool(arguments.workers, TruthTable.activate, (arguments.split,))
    identities = [str(x) for x in np.load(paths.lattice() / f"stick/{paths.DATASET}_{arguments.split}.npz")["ids"]]
    count = arguments.n or len(identities)
    lists = ReflectionLists(arguments.lists) if arguments.lists else None
    assert lists is None or lists.ids == identities, "list dump order differs from the stick cache"
    if arguments.baseline:
        items, unrefined = ListProposals.lists_as_candidates(lists, count), True
        meta = {"baseline": arguments.lists, "note": "candidate 0 = greedy list; fom/oracle over greedy + K samples"}
    else:
        model, checkpoint = DiffusionCheckpoint.load(arguments.ckpt, torch.device("cuda"))
        arm = checkpoint["cfg"]["arm"]
        inputs = ListProposals.inputs(arguments.input, lists, arguments.split, identities[:count])
        proposals, sampling_started = (
            ListProposals(model, arguments.k, arguments.steps or None, arguments.bs),
            time.time(),
        )
        generator, items = torch.Generator(device="cuda").manual_seed(0), [[] for _ in inputs]
        for list_index in range(len(inputs[0])):
            proposals.propose(inputs, list_index, generator, items)
            print(f"sampled list {list_index + 1}/{len(inputs[0])}  {time.time() - sampling_started:.0f}s", flush=True)
        unrefined = arm == "D"
        meta = {"ckpt": arguments.ckpt, "arm": arm, "input": arguments.input, "lists": arguments.lists}
        meta.update(k=arguments.k, steps=arguments.steps)
    jobs = [(identities[i], items[i], unrefined, True) for i in range(count)]
    with pool:
        rows = pool.map(CandidateScoring.evaluate, jobs, chunksize=8)
    result = {"meta": meta, "split": arguments.split, "n": count, "sec": time.time() - started}
    result.update(EvaluationSummary(arguments.split).summarise(rows, identities[:count]))
    path = EvaluationSummary.write(arguments.name, result, rows)
    EvaluationSummary.report(result)
    print("wrote", path, f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
