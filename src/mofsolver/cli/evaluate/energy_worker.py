# energy_worker.py
"""Relaxed energies of a list of structures, in the environment with mace-torch; resumes an existing output.

    python -m mofsolver.cli.evaluate.energy_worker IN.jsonl OUT.jsonl [--dtype float32] [--shard i/n] [--steps 300]

IN: one JSON per line {key, z, lat, frac}; OUT: {key, n, e_sp, e_relax (eV/atom), steps, converged, fmax, dmin_relax,
frac_relax}.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

from mofsolver.assembly.relaxation.relaxed_energy import RelaxedEnergy
from mofsolver.utils.io.result_files import ResultFiles

PRINT_EVERY = 20


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inp")
    parser.add_argument("out")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th structure from the i-th")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--steps", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    shard, shards = map(int, args.shard.split("/"))
    warnings.filterwarnings("ignore")
    items = ResultFiles.read_lines(Path(args.inp))[shard::shards]
    done = {row["key"] for row in ResultFiles.read_lines(Path(args.out))}
    energy = RelaxedEnergy(args.device, args.dtype, steps=args.steps)
    started = time.time()
    with open(args.out, "a") as handle:
        for k, item in enumerate(items):
            if item["key"] in done:
                continue
            try:
                result = energy.run(item["z"], item["lat"], item["frac"])
            except Exception as error:  # noqa: BLE001
                result = dict(error=str(error)[:200])
            handle.write(json.dumps(dict(key=item["key"], **result)) + "\n")
            handle.flush()
            if k % PRINT_EVERY == 0:
                print(f"{k}/{len(items)} {time.time() - started:.0f}s", flush=True)
    print("done", f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
