# error_model.py
"""Error model of the Reflection Transformer, fitted on its validation lists: intensity-dependent loss of reflections,
position and intensity errors, spurious peaks.

    python -m mofsolver.cli.train.error_model --lists <lists.npz> --out <error_model.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.core.representation.reflections.reflection_lists import ReflectionLists
from mofsolver.models.lattice_diffusion.list_error_model import MATCH_WINDOW, ListErrorModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lists", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    assert arguments.split != "test", "the error model is never fitted on test"
    sticks = dict(np.load(paths.lattice() / f"stick/{paths.DATASET}_{arguments.split}.npz"))
    fitted = ListErrorModel.fit(sticks, ReflectionLists(arguments.lists))
    out = {"source": arguments.lists, "split": arguments.split, "n_structures": len(sticks["ids"])}
    out.update(match_window_deg=MATCH_WINDOW, **fitted)
    Path(arguments.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    print("drop_p by log10 I bin", np.round(out["drop_p"], 3).tolist())


if __name__ == "__main__":
    main()
