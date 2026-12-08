# evaluation_summary.py
"""Rates of the scored candidates of the diffusion programs, overall and on subsets, and their output files."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mofsolver import paths

from .list_summary import summarise_candidates

MODES = ("raw", "ref")
SMALL_ATOMS, LARGE_ATOMS = 256, 400
COLUMNS = ("inv_hkl_rec", "inv_hkl_prec", "lat_ok", "inv_match10", "whole_list_inv", "exact_hkl_rec")


class EvaluationSummary:
    """The modes are the raw candidates (labels as given) and the refined ones; the subsets are primitive and centred
    lattices, small and large structures, and the structures the v2 Reflection Transformer did not see in training
    (exclusions.json)."""

    def __init__(self, split: str) -> None:
        self.split = split

    def subsets(self, identities: Sequence[str]) -> dict[str, np.ndarray]:
        sticks = np.load(paths.lattice() / f"stick/{paths.DATASET}_{self.split}.npz")
        atoms_of = dict(zip(map(str, sticks["ids"]), sticks["n_atoms"], strict=True))
        exclusions = json.loads((paths.lattice() / "exclusions.json").read_text())
        seen = set(exclusions[self.split]["filenames"]) if self.split in exclusions else set()
        atoms = np.array([atoms_of[identity] for identity in identities])
        return {
            "atoms_le_256": atoms <= SMALL_ATOMS,
            "atoms_gt_400": atoms > LARGE_ATOMS,
            "unseen_by_v2_model": np.array([identity not in seen for identity in identities]),
        }

    def summarise(self, rows: Sequence[dict], identities: Sequence[str]) -> dict:
        centring = np.array([row["n_c"] for row in rows])
        subsets = {"primitive_n_c=1": centring == 1, "centred_n_c>1": centring > 1, **self.subsets(identities)}
        out = {}
        for mode in MODES:
            summary = summarise_candidates(rows, mode)
            if not summary:
                continue
            out[mode] = summary
            out[mode + "__subsets"] = {
                name: summarise_candidates([row for row, keep in zip(rows, members, strict=True) if keep], mode)
                for name, members in subsets.items()
                if members.any()
            }
        return out

    @staticmethod
    def write(name: str, result: dict, rows: Sequence[dict]) -> Path:
        """runs/eval/<name>.json and the scored rows, runs/eval/<name>__rows.npy."""
        target = paths.lattice() / "runs" / "eval" / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1))
        np.save(target.with_name(f"{name}__rows.npy"), np.array(rows, dtype=object), allow_pickle=True)
        return target

    @staticmethod
    def report(result: dict) -> None:
        for mode in MODES:
            for name, rates in result.get(mode, {}).items():
                if isinstance(rates, dict):
                    print(f"{mode:4s} {name:10s} " + " ".join(f"{column} {rates[column]:6.2f}" for column in COLUMNS))
