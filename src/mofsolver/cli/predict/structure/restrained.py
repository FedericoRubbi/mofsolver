# restrained.py
"""Restrained relaxation of a list of items (relaxation.restrained_relaxation), in the environment with mace-torch.

    python -m mofsolver.cli.predict.structure.restrained in.json out.json [--steps 300] [--free-steps 0] \\
        [--potential umof-mh|mace-mp-0]
"""

import argparse
import json
import os

from mofsolver.assembly.relaxation.restrained_relaxation import POTENTIALS, RestrainedRelaxation

PROGRESS_EVERY = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inp")
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--free-steps", type=int, default=0)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--model", default="medium")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--potential", choices=POTENTIALS, default=os.environ.get("MOFSOLVER_POTENTIAL", "umof-mh"))
    arguments = parser.parse_args()
    calculator = RestrainedRelaxation.potential(arguments.potential, arguments.model, arguments.dtype)
    relaxation = RestrainedRelaxation(calculator, arguments.steps, arguments.free_steps, arguments.fmax)
    with open(arguments.inp) as handle:
        items = json.load(handle)
    results = []
    for k, item in enumerate(items):
        results.append(relaxation.relax(item))
        if (k + 1) % PROGRESS_EVERY == 0:
            print(f"{k + 1}/{len(items)}", flush=True)
            with open(arguments.out, "w") as handle:
                json.dump(results, handle)
    with open(arguments.out, "w") as handle:
        json.dump(results, handle)


if __name__ == "__main__":
    main()
