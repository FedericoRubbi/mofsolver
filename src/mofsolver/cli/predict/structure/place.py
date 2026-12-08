# place.py
"""Placements -> relaxed candidates: geometric refinement of all starts, hydrogens, checks, restrained relaxation of the
best, checks again.

    python -m mofsolver.cli.predict.structure.place --panel bench_hmof_test --cell pred --connectivity gen.npz \\
        --init place.npz \
        --starts 64 --steps 1500 --mace-top 2 --out <dir>

`--connectivity reference` places the deposited connectivity; `--init random` starts from random poses (ablation),
`--init oracle` from the reference placement plus noise.
"""

import argparse
import json
from pathlib import Path

from mofsolver.assembly.placement.runs.placement_run import PlacementRun
from mofsolver.assembly.placement.runs.placement_settings import PlacementSettings
from mofsolver.assembly.placement.runs.run_summary import RunSummary
from mofsolver.assembly.placement.runs.start_relaxation import relax_starts
from mofsolver.cli.wandb_log import log_eval

NOTES = (
    "valid_pre@K: any of the K lowest-objective starts valid before relaxation; valid_restrained / valid_free @K: "
    "after MACE with bond restraints / after the short unrestrained stage, for the best-M starts. Validity = "
    "independent evaluator (thesis, Appendix A)."
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=["true", "pred"], default="true")
    parser.add_argument("--init", default="random")
    parser.add_argument("--connectivity", default="reference")
    parser.add_argument("--reuse-mace", default=None, help="earlier run dir: identical MACE inputs are reused")
    parser.add_argument("--starts", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--mace-top", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--panel", default="dev")
    parser.add_argument("--dims", default="1,2,3")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-mode", default="disabled")
    parser.add_argument("--name")
    parser.add_argument("--mace-procs", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    out = Path(arguments.out)
    (out / "cifs").mkdir(parents=True, exist_ok=True)
    fields = PlacementSettings.__dataclass_fields__
    run = PlacementRun(PlacementSettings(**{name: getattr(arguments, name) for name in fields}))
    placed, before = run.evaluate_starts(run.place_all())
    relaxed, after, seconds = relax_starts(
        placed, run.records, arguments.mace_top, arguments.reuse_mace, arguments.mace_procs, arguments.workers, out
    )
    summary = RunSummary(run.records, before, after, relaxed, arguments.mace_top)
    rows = summary.rows(out)
    totals, keys = summary.aggregate(rows, arguments.starts, vars(arguments), seconds)
    (out / "summary.json").write_text(json.dumps({"summary": totals, "rows": rows}, indent=1, default=str))
    print(json.dumps({k: v for k, v in totals.items() if k != "config"}, indent=1, default=str))
    headline = {f"{k} %": round(100 * v, 1) for k, v in totals["all"].items()} | {"n_structures": len(rows)}
    headline["median place seconds"] = totals["place_seconds_median"]
    table = [
        {
            "sample_id": r["sample_id"],
            "group": r["group"],
            "dim": r["dim"],
            "atoms": r["n_atoms"],
            "lattice": r["lattice_stratum"],
        }
        | {k: r.get(k) for k in keys}
        | {"best_loss": min(r["loss"]) if "loss" in r else None}
        for r in rows
    ]
    name = (
        arguments.name
        or f"{arguments.panel}:{arguments.cell}:{Path(arguments.connectivity).stem}:{Path(arguments.init).stem}"
    )
    files = [str(out / "summary.json")]
    tags = [arguments.panel, arguments.cell]
    url = log_eval(
        name,
        "eval_place",
        vars(arguments),
        headline,
        table,
        tags=tags,
        mode=arguments.wandb_mode,
        files=files,
        notes=NOTES,
    )
    print("wandb:", url)


if __name__ == "__main__":
    main()
