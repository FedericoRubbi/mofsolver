# pattern_refinement_worker.py
"""One shard of the refinement against the pattern (relaxation.pattern_refinement), in the environment with
mace-torch; resumes an existing output.

    python -m mofsolver.cli.predict.structure.pattern_refinement_worker <dataset> <panel> <method> --lam 1 \\
        --steps 100 --tag refined --shard 0/4
"""

import argparse
import json
import time
import warnings

from mofsolver.assembly.relaxation.pattern_refinement import PatternRefinement
from mofsolver.assembly.relaxation.pattern_refinement_runs import PatternRefinementRuns
from mofsolver.assembly.relaxation.relaxed_energy import RelaxedEnergy
from mofsolver.utils.io.json_lines import read_json_lines

PROGRESS_EVERY = 50


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("panel")
    parser.add_argument("method")
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--tag", default="refined")
    parser.add_argument("--shard", default="0/1", help="i/n, or 'retry' for the items of the first pass that failed")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    runs = PatternRefinementRuns(arguments.dataset, arguments.panel, arguments.method, arguments.tag)
    shard, shards, source, target = runs.shard_files(arguments.shard)
    items = read_json_lines(source)[shard::shards]
    done = {result["key"] for result in read_json_lines(target)} if target.exists() else set()
    potential, started = RelaxedEnergy.mace_calculator("cuda", "float32"), time.time()
    refinement = PatternRefinement(potential, arguments.lam, arguments.steps)
    with open(target, "a") as handle:
        for k, item in enumerate(items):
            if item["key"] in done:
                continue
            handle.write(json.dumps(refinement.refine(item)) + "\n")
            handle.flush()
            if k % PROGRESS_EVERY == 0:
                print(f"{k}/{len(items)} {time.time() - started:.0f}s", flush=True)
    print("done", f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
