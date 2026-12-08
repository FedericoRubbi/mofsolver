# feature_assembly.py
"""Third stage of the featuriser: per set and split, the sticks (stick/<set>_<split>.npz, packed for the sets in
PACKED) and the linker slots (lig/<set>_<split>.npz: rows of the linker table, -1 for empty slots), with an audit."""

import json
import pickle
from collections.abc import Iterator

import numpy as np

from mofsolver import paths
from mofsolver.core.diffraction.record_reflections import MAX_STICKS

from .pack_reflections import pack
from .record_linkers import MAX_LINKERS

PACKED = {"hfairmof31"}  # a padded set of 2 M structures would need about 18 GB of memory
STICK_KEYS = ("ids", "st_p", "st_v", "st_h", "st_n", "lattice", "n_atoms")


def shards(dataset: str, split: str) -> list:
    raw = paths.lattice() / "raw"
    return [path for path in sorted(raw.glob(f"{dataset}_{split}_*.pkl")) if path.stem.split("_")[0] == dataset]


def write_sticks(dataset: str, split: str) -> tuple[np.ndarray, np.ndarray, list, list[dict]]:
    """(ids, sticks per structure, linker SMILES per structure, shard audits); packed sets are packed shard by shard."""
    stick_directory = paths.lattice() / "stick"
    smiles, audits = [], []

    def parts() -> Iterator[dict]:
        for path in shards(dataset, split):
            part = pickle.loads(path.read_bytes())
            smiles.extend(part["smiles"])
            audits.append(part["audit"])
            yield {key: part[key] for key in STICK_KEYS}

    if dataset in PACKED:
        sticks = pack(parts())
        np.savez(stick_directory / f"{dataset}_{split}.ragged.npz", **sticks)
    else:
        loaded = list(parts())
        sticks = {key: np.concatenate([part[key] for part in loaded]) for key in STICK_KEYS}
        np.savez(stick_directory / f"{dataset}_{split}.npz", **sticks)
    assert len(set(sticks["ids"].tolist())) == len(sticks["ids"]), f"{dataset}/{split}: duplicate ids"
    return sticks["ids"], sticks["st_n"], smiles, audits


def assemble() -> None:
    lattice = paths.lattice()
    table = np.load(lattice / "lig/linkers.npz", allow_pickle=True)
    row_of = {str(s): i for i, s in enumerate(table["smiles"])}
    table_audit = json.loads((lattice / "lig/table_audit.json").read_text())
    (lattice / "stick").mkdir(parents=True, exist_ok=True)
    audit = {}
    pairs = {tuple(path.stem.split("_")[:2]) for path in (lattice / "raw").glob("*.pkl")}
    for dataset, split in sorted(pair for pair in pairs if pair[0] in table_audit["sets"]):
        ids, counts, smiles, audits = write_sticks(dataset, split)
        linker_ids = np.full((len(ids), MAX_LINKERS), -1, np.int32)
        linker_counts = np.zeros(len(ids), np.int16)
        for i, linkers in enumerate(smiles):
            for j, linker in enumerate((linkers or [])[:MAX_LINKERS]):
                linker_ids[i, j] = row_of[linker]
            linker_counts[i] = min(len(linkers or []), MAX_LINKERS)
        np.savez(lattice / f"lig/{dataset}_{split}.npz", ids=ids, lig_ids=linker_ids, n_lig=linker_counts)
        entry = {key: int(sum(shard[key] for shard in audits)) for key in audits[0]}
        entry |= {
            "n": len(ids),
            "without_linkers": int((linker_counts == 0).sum()),
            "linker_slots": int(linker_counts.sum()),
        }
        entry["slots_outside_v2_table"] = int((linker_ids >= table_audit["table_original"]).sum())
        entry["saturated_640"] = int((counts >= MAX_STICKS).sum())
        audit[f"{dataset}_{split}"] = entry
        print(dataset, split, entry, flush=True)
    (lattice / "featurise_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
