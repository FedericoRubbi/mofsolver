# hmof_linkers.py
"""The linkers of an hMOF test target as MOFSolver receives them: the carbon-bearing linker blocks of its coarse row
with their SMILES and counts."""

import collections
import json

import numpy as np

from mofsolver import paths
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK


class HmofLinkers:
    def __init__(self) -> None:
        cache = paths.cache("hmof")
        rows = np.load(f"{cache}/test.npy", allow_pickle=True).tolist()
        self.rows = {row["sample_id"]: row for row in rows}
        self.types = {}
        for split in paths.SPLITS:
            with open(f"{cache}/registry_{split}.json") as handle:
                self.types.update(json.load(handle)["types"])

    def linkers(self, target: int) -> list[tuple[str, int]] | None:
        """[(smiles, count)]; None when the target has no coarse row."""
        row = self.rows.get(f"test:{target}")
        if row is None:
            return None
        blocks = (str(row["block_id"][u]) for u in range(len(row["z"])) if row["role"][u] == ROLE_BLOCK)
        out = []
        for block, count in collections.Counter(blocks).items():
            kind = self.types.get(block, {})
            if 6 in kind.get("z", []) and kind.get("smiles"):
                out.append((kind["smiles"], count))
        return out
