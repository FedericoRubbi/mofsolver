# training_data.py
"""What the topology trainings read: the rows of the training files, the merged linker registries (automorphisms and
candidate relations), the frozen linker embeddings, the positive-class weights of the three kinds of variables and the
residual pool of predicted cells."""

import glob
import json
from pathlib import Path

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.coarse.candidate_relations import CandidateRelations
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL
from mofsolver.models.linker_encoder.linker_embeddings import LinkerEmbeddings

from .residual_pool import ResidualPool


def class_weights(rows: list[dict], donors: bool) -> tuple[float, float, float]:
    """(ordinary, metal-block, channel) weights negatives / positives of the training rows."""
    ordinary = ordinary_bonds = metal_block = metal_block_bonds = channels = channel_bonds = 0
    for row in rows:
        upper = np.triu(row["free_mask"], 1)
        pairs = np.triu(row["mb_mask"], 1) if donors else np.zeros_like(upper)
        ordinary += int((upper & ~pairs).sum())
        ordinary_bonds += int((upper & ~pairs & (row["adjacency"] == 1)).sum())
        metal_block += int(pairs.sum())
        metal_block_bonds += int((pairs & (row["adjacency"] == 1)).sum())
        channels += int(row["block_K"][row["role"] == ROLE_BLOCK].sum() * (row["role"] == ROLE_METAL).sum())
        channel_bonds += len(row["chan_pos"])
    w_ord = (ordinary - ordinary_bonds) / max(1, ordinary_bonds)
    w_mb = (metal_block - metal_block_bonds) / max(1, metal_block_bonds) if metal_block else 1.0
    w_chan = (channels - channel_bonds) / max(1, channel_bonds) if donors else 1.0
    return w_ord, w_mb, w_chan


class TrainingData:
    def __init__(
        self, train: str, registries: str, ligand_cache: str, device: str, donors: bool, train_limit: int | None = None,
        residual_pool: str | None = None, exclusions: str | None = None,
    ) -> None:  # fmt: skip
        """train, registries: glob patterns and paths, comma-separated; the residual pool of the predicted cells (with
        the validation structures `exclusions` drops) when given, the true cells otherwise."""
        files = sorted(f for pattern in train.split(",") for f in glob.glob(pattern))
        assert files, train
        rows = [r for f in files for r in np.load(f, allow_pickle=True).tolist()]
        self.rows = rows[:train_limit] if train_limit else rows
        for row in self.rows:
            row.pop("block_xyz", None)  # geometry never enters the denoiser
        self.registry = LinkerRegistry()
        for path in registries.split(","):
            if Path(path).exists():
                self.registry.merge(LinkerRegistry.load(path))
        self.automorphisms = {i: np.asarray(t["aut"], np.int64) for i, t in self.registry.types.items()}
        self.relations = CandidateRelations(self.registry)
        self.embeddings = LinkerEmbeddings(ligand_cache, device=device)
        self.weights = class_weights(self.rows, donors)
        self.pool = None
        if residual_pool:
            dropped = json.loads(Path(exclusions).read_text())["val"]["dropped"]
            self.pool = ResidualPool(residual_pool, exclude_ids=dropped)
        self.files = files

    def summary(self) -> dict:
        missing = sum(
            1
            for r in self.rows
            for i in np.where(r["role"] == ROLE_BLOCK)[0]
            if r["block_id"][i] not in self.embeddings.row_of
        )
        weights = dict(zip(("w_ord", "w_mb", "w_chan"), self.weights, strict=True))
        out = {
            "train_files": self.files,
            "rows": len(self.rows),
            "types": len(self.registry.types),
            "blocks_missing_from_ligand_cache": missing,
        }
        return out | weights | {"residual_pool": self.pool.audit if self.pool else None}
