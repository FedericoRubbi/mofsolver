# candidate_pool.py
"""The 447 refined candidate cells per pattern and the selection by figure of merit (thesis, Section 'Refinement and
Selection').

The rows (runs/eval/<row>__<split>__rows.npy, written by scripts/hmof/05_lattice.sh), with their candidates per pattern:
    lists               Reflection Transformer, greedy and 16 sampled lists, refined           17
    lists_edited        and 8 Lattice DDPM edits (SDEdit) around each of those lists         153, includes the 17
    lists_relabelled    the 17 lists re-labelled by the Indexing MDLM                          17
    ddpm_alone          16 proposals of the Lattice DDPM from the observed peaks               16
    mdlm_alone          16 proposals of the Indexing MDLM from the observed peaks              16
    more_lists          greedy and 48 further sampled lists                                    49
    more_lists_edited   and 4 Lattice DDPM edits around each of those lists                   245 (49 of more_lists)
"""

from pathlib import Path

import numpy as np

from mofsolver import paths

POOL = ("lists_edited", "lists_relabelled", "ddpm_alone", "mdlm_alone", "more_lists", "more_lists_edited")
EDITS_PER_LIST = 5  # more_lists_edited: each list followed by its 4 edits


class CandidatePool:
    def __init__(self, rows_dir: str | Path | None = None) -> None:
        self.rows_dir = Path(rows_dir or paths.lattice() / "runs" / "eval")

    def row(self, name: str, split: str) -> dict[str, list[dict]]:
        """{structure: refined candidate scores} of one row."""
        rows = np.load(self.rows_dir / f"{name}__{split}__rows.npy", allow_pickle=True)
        return {r["sid"]: r["ref"] for r in rows}

    def pool(self, split: str) -> dict[str, list[dict]]:
        """{structure: the 447 refined candidates} in the order of POOL (a tie of the figure of merit goes to the
        earlier one); the lists of more_lists_edited, already in more_lists, are not repeated."""
        rows = {name: self.row(name, split) for name in POOL}
        structures = sorted(set.intersection(*[set(r) for r in rows.values()]))
        out = {}
        for s in structures:
            edited = rows["more_lists_edited"][s]
            out[s] = (
                rows["lists_edited"][s]
                + rows["lists_relabelled"][s]
                + rows["ddpm_alone"][s]
                + rows["mdlm_alone"][s]
                + rows["more_lists"][s]
                + edited[len(edited) // EDITS_PER_LIST :]
            )
        return out

    @staticmethod
    def selected(candidates: list[dict]) -> dict:
        """The candidate with the highest de Wolff figure of merit."""
        return max(candidates, key=lambda c: c["fom"])
