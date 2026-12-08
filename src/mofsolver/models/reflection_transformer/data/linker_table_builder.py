# linker_table_builder.py
"""Second stage of the featuriser: the linker table (lig/linkers.npz, lig/branches.npz) of the SMILES in the raw shards
of some sets, appended to an earlier table (lig_base/) whose rows keep their indices. New SMILES are ordered set by set,
so that the table of the first set is a prefix of the full one; linkers built in an earlier run (lig/built/*.pkl) are
not built again."""

import json
import pickle
import time

import numpy as np

from mofsolver import paths
from mofsolver.utils.parallel.bounded_workers import BoundedWorkers

from .linker_conformers import CONFORMERS, FINGERPRINT_BITS, MAX_TORSIONS, build_linker
from .record_linkers import MAX_LINKER_ATOMS
from .torsion_branches import torsion_branches

SET_ORDER = [paths.DATASET, "hfairmof", "hfairmof31"]
BUILD_LIMIT = 120  # s per SMILES
BUILD_CHUNK = 4000


def base_table() -> tuple[dict, dict]:
    """The earlier table and branches if present (Fair-MOF), else empty ones (hMOF-100)."""
    base = paths.lattice() / "lig_base"
    if (base / "linkers.npz").exists():
        return dict(np.load(base / "linkers.npz", allow_pickle=True)), dict(np.load(base / "branches.npz"))
    atoms, conformers, torsions = MAX_LINKER_ATOMS, CONFORMERS, MAX_TORSIONS
    table = {
        "smiles": np.array([], dtype=str),
        "fp": np.zeros((0, FINGERPRINT_BITS), np.uint8),
        "n_heavy": np.zeros(0, np.int16),
        "n_rings": np.zeros(0, np.int16),
        "conf": np.zeros((0, conformers, atoms, 3), np.float16),
        "conf_z": np.zeros((0, atoms), np.int16),
        "conf_n": np.zeros(0, np.int16),
        "tors": np.zeros((0, torsions, 4), np.int16),
        "n_tors": np.zeros(0, np.int16),
        "has_3d": np.zeros(0, np.uint8),
    }
    return table, {"branch": np.zeros((0, torsions, atoms), np.uint8)}


def new_smiles(sets: list[str], known: set[str]) -> list[str]:
    raw, found = paths.lattice() / "raw", {}
    for dataset in (s for s in SET_ORDER if s in sets):
        for shard in sorted(raw.glob(f"{dataset}_*.pkl")):
            if shard.stem.split("_")[0] != dataset:  # "hfairmof_*" must not match "hfairmof31_*"
                continue
            for smiles in pickle.loads(shard.read_bytes())["smiles"]:
                found.update({s: None for s in smiles or [] if s not in known and s not in found})
    return list(found)


def built_linkers(smiles: list[str], workers: int) -> tuple[list[dict], int]:
    """The records of build_linker, from lig/built/ or built now in chunks saved there; (records, timeouts)."""
    directory = paths.lattice() / "lig" / "built"
    directory.mkdir(parents=True, exist_ok=True)
    built = {}
    for path in sorted(directory.glob("*.pkl")):
        built.update(pickle.loads(path.read_bytes()))
    todo = [s for s in smiles if s not in built]
    print(f"table + new {len(smiles)} ({len(smiles) - len(todo)} already built)", flush=True)
    started, timeouts = time.time(), 0
    runner = BoundedWorkers(build_linker, workers, BUILD_LIMIT, lambda s: {"smiles": s, "ok": False, "timeout": True})
    for start in range(0, len(todo), BUILD_CHUNK):
        part = todo[start : start + BUILD_CHUNK]
        records, stopped = runner.map(part)
        timeouts += stopped
        chunk = dict(zip(part, records, strict=True))
        destination = directory / f"{int(time.time() * 1000)}.pkl"
        destination.with_suffix(".tmp").write_bytes(pickle.dumps(chunk, protocol=4))
        destination.with_suffix(".tmp").rename(destination)
        built.update(chunk)
        print(
            f"  built {start + len(part)}/{len(todo)} ({time.time() - started:.0f}s, timeouts {timeouts})", flush=True
        )
    return [built[s] for s in smiles], timeouts


def appended(table: dict, records: list[dict]) -> dict:
    """The table with one row per record (zeros where a record has no fingerprint or no conformers)."""
    first = len(table["smiles"])
    out = {
        key: np.concatenate([v, np.zeros((len(records),) + v.shape[1:], v.dtype)])
        for key, v in table.items()
        if key != "smiles"
    }
    out["smiles"] = np.array([str(s) for s in table["smiles"]] + [r["smiles"] for r in records], dtype=object).astype(
        str
    )
    for row, record in enumerate(records, start=first):
        if record["ok"]:
            for key in ("fp", "n_heavy", "n_rings"):
                out[key][row] = record[key]
        if "conf" in record:
            out["conf"][row] = record["conf"].astype(np.float16)
            out["conf_z"][row, : record["conf_n"]] = record["conf_z"]
            for key in ("conf_n", "tors", "n_tors"):
                out[key][row] = record[key]
            out["has_3d"][row] = 1
    for key, values in table.items():  # the earlier rows are unchanged
        assert (
            (out[key][:first] == values).all()
            if key != "smiles"
            else list(out[key][:first]) == [str(s) for s in values]
        )
    return out


def build_table(sets: list[str], workers: int) -> None:
    table, branches = base_table()
    smiles = new_smiles(sets, {str(s) for s in table["smiles"]})
    records, timeouts = built_linkers(smiles, workers)
    first = len(table["smiles"])
    extended = appended(table, records)
    directory = paths.lattice() / "lig"
    np.savez(directory / "linkers.npz", **extended)
    jobs = [
        (i, str(extended["smiles"][i]), extended["tors"][i], int(extended["n_tors"][i]), int(extended["conf_n"][i]))
        for i in range(first, len(extended["smiles"]))
    ]
    empty = np.zeros(branches["branch"].shape[1:], branches["branch"].dtype)
    moved, branch_timeouts = BoundedWorkers(torsion_branches, workers, BUILD_LIMIT, lambda job: (job[0], empty)).map(
        jobs
    )
    masks = np.concatenate(
        [branches["branch"], np.zeros((len(jobs),) + branches["branch"].shape[1:], branches["branch"].dtype)]
    )
    for row, mask in moved:
        masks[row] = mask
    np.savez(directory / "branches.npz", branch=masks, n_usable=((masks.sum(-1) > 0).sum(-1)).astype(np.int16))
    audit = {
        "sets": sets,
        "table_original": first,
        "appended": len(records),
        "appended_ok": int(sum(r["ok"] for r in records)),
    }
    audit["appended_with_conformers"] = int(sum("conf" in r for r in records))
    audit |= {"build_timeouts": int(sum(bool(r.get("timeout")) for r in records)), "branch_timeouts": branch_timeouts}
    audit["build_limit_s"] = BUILD_LIMIT
    (directory / "table_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit), flush=True)
