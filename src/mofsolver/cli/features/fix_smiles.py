# fix_smiles.py
"""SMILES from the bond graph for the linker types whose conformers failed on the SMILES perceived from coordinates
(needed on hMOF-100, whose geometries are distorted): Open Babel receives the atoms, coordinates and exactly the bonds
of the type and perceives only bond orders. The failed entries are removed from conformers.npz, so that
`build_conformers` redoes them.

    python -m mofsolver.cli.features.fix_smiles
"""

import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from mofsolver import paths
from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.linker_smiles import graph_smiles
from mofsolver.paths import SPLITS

FAILED = frozenset({"skeleton_mismatch", "smiles_unsanitisable"})
WORKERS = 12


def main() -> None:
    cache = paths.cache()
    table = ConformerTable.load([cache / "conformers.npz"])
    registries = {split: LinkerRegistry.load(cache / f"registry_{split}.json") for split in SPLITS}
    jobs: dict[str, dict] = {}
    for registry in registries.values():
        for identity, type_record in registry.types.items():
            entry = table.entries.get(identity)
            if entry is not None and entry.status in FAILED and identity not in jobs:
                jobs[identity] = type_record
    print("types to fix", len(jobs), Counter(table.entries[i].status for i in jobs), flush=True)
    with Pool(WORKERS) as pool:
        fixed = dict(pool.map(graph_smiles, list(jobs.items()), chunksize=8))
    for split, registry in registries.items():
        updated = [identity for identity in fixed if identity in registry.types]
        for identity in updated:
            type_record = registry.types[identity]
            type_record["smiles_xyz"] = type_record.get("smiles")
            type_record["smiles"] = fixed[identity]
            type_record["smiles_source"] = "openbabel_graph_bond_orders"
        registry.save(cache / f"registry_{split}.json")
        print(split, "updated", len(updated))
    for identity in fixed:
        del table.entries[identity]
    table.save(cache / "conformers.npz")
    audit = dict(fixed=len(fixed), examples=list(fixed.items())[:10])
    Path(cache / "fix_smiles.audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print("removed from conformers.npz", len(fixed))


if __name__ == "__main__":
    main()
