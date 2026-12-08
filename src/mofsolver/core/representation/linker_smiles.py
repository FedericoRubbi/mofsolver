# linker_smiles.py
"""SMILES of a linker type from its bond graph: Open Babel receives the atoms, coordinates and exactly the bonds of the
type and perceives only bond orders (for the types whose conformers failed on the SMILES perceived from coordinates,
as on the distorted geometries of hMOF-100)."""

import networkx as nx
import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.chemistry.openbabel_smiles import smiles_from_bonds
from mofsolver.utils.io.record_store import RecordStore

from .coarse.roles import ROLE_BLOCK
from .coarse.row import CoarseRow


def graph_smiles(job: tuple[str, dict]) -> tuple[str, str]:
    """SMILES of a type from its first occurrence ('smiles_from' = 'split:index'), unwrapped along the bonds of the type
    with the nearest image of every bonded atom."""
    identity, type_record = job
    split, index = type_record["smiles_from"].split(":")
    record = RecordStore(split).read(int(index))
    row = CoarseRow.build(record, split, int(index), 256, LinkerRegistry(), keep_geometry=True)
    node = next(u for u in range(len(row["z"])) if row["role"][u] == ROLE_BLOCK and row["block_id"][u] == identity)
    atoms = np.asarray(row["block_atoms"][node])
    lattice = np.asarray(record["lattice_matrix"], float)
    fractional = np.asarray(record["atom_frac_pos"], float) % 1.0  # [N, 3]
    bonds = [tuple(edge) for edge in type_record["edges"]]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(atoms)))
    graph.add_edges_from(bonds)
    positions = {0: fractional[atoms[0]] @ lattice}
    stack = [0]
    while stack:
        parent = stack.pop()
        for child in graph.neighbors(parent):
            if child in positions:
                continue
            step = fractional[atoms[child]] - fractional[atoms[parent]]  # [3]
            step -= np.round(step)
            positions[child] = positions[parent] + step @ lattice
            stack.append(child)
    coordinates = np.asarray([positions[k] for k in range(len(atoms))])  # [n, 3]
    return identity, smiles_from_bonds(type_record["z"], coordinates, bonds)
