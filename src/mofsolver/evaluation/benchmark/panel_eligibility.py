# panel_eligibility.py
"""Whether an hMOF-100 instance can enter a panel: Topology MiDi can express it (in the coarse representation,
dimension 1-3, no wildcard contact, conformers for every linker type), with the panel entry of an eligible one."""

import json

import numpy as np

from mofsolver import paths
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK

SIZE_BINS = ((0, 60), (61, 100), (101, 160), (161, 256))


class PanelEligibility:
    def __init__(self, split: str) -> None:
        cache = paths.cache()
        conformers = np.load(cache / "conformers.npz", allow_pickle=True)
        self.has_conformers = {str(i): int(n) > 0 for i, n in zip(conformers["ids"], conformers["n_conf"], strict=True)}
        self.rows = {r["sample_id"]: r for r in np.load(cache / f"{split}.npy", allow_pickle=True).tolist()}
        audit = json.loads((cache / f"audit/audit_{split}_per_structure.json").read_text())
        self.audit = {f"{split}:{row['idx']}": row for row in audit}

    def verdict(self, sample_id: str) -> tuple[dict | None, str]:
        """(panel entry, 'eligible') or (None, the reason of the exclusion)."""
        row, audit = self.rows.get(sample_id), self.audit.get(sample_id)
        if row is None:
            return None, "not_in_cache"
        if audit is None:
            return None, "audit_excluded"
        if audit["main_rank"] not in (1, 2, 3):
            return None, "dimension_0"
        if audit["n_wildcard"]:
            return None, "wildcard_donor"
        blocks = [row["block_id"][u] for u in range(len(row["z"])) if row["role"][u] == ROLE_BLOCK]
        if not all(self.has_conformers.get(block, False) for block in blocks):
            return None, "no_conformers"
        size_bin = next(f"{low}-{high}" for low, high in SIZE_BINS if low <= audit["n_atoms"] <= high)
        entry = {
            "sample_id": sample_id,
            "filename": row["filename"],
            "n_atoms": audit["n_atoms"],
            "n_coarse": len(row["z"]),
        }
        entry |= {"dim": audit["main_rank"], "index": audit["main_index"], "n_comp": audit["n_comp"]}
        entry |= {"comp_ranks": audit["comp_ranks"], "max_shift": audit["max_shift_ours"]}
        return entry | {"cell_true": np.round(row["cell_true"], 4).tolist(), "size_bin": size_bin}, "eligible"
