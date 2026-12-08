# sample.py
"""Ten samples per target of a trained XRDSol model on a panel: the command line of its evaluate_fairmof.py, reading
the panel database given by --data-lmdb.

    python -m mofsolver.cli.baselines.xrdsol.sample --data-lmdb <panel test.lmdb> <evaluate_fairmof.py arguments>
"""

import argparse
import sys

import evaluate_fairmof  # noqa: I001  (on the path once released is imported)

from mofsolver.baselines.xrdsol.released import SOURCE

CLI = 'if __name__ == "__main__":'


def panel_builder(path: str) -> object:
    def build_dataset(configuration: object, split: str) -> object:
        from xrdsol.pl_data.fairmof import FairMOFDataset

        return FairMOFDataset(name="benchmark panel", path=path, max_atoms=configuration.data.max_atoms)

    return build_dataset


def main() -> None:
    if "--data-lmdb" not in sys.argv:
        raise SystemExit("--data-lmdb required")
    position = sys.argv.index("--data-lmdb")
    evaluate_fairmof.build_dataset = panel_builder(sys.argv[position + 1])
    del sys.argv[position : position + 2]
    with open(f"{SOURCE}/scripts/evaluate_fairmof.py") as handle:
        source = handle.read()
    command_line = source[source.index(CLI) :].replace(CLI, "if True:")  # the released command line, unchanged
    exec(compile(command_line, "evaluate_fairmof_cli", "exec"), dict(vars(evaluate_fairmof), argparse=argparse))  # noqa: S102


if __name__ == "__main__":
    main()
