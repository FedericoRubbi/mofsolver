# deposited_reference.py
"""A deposited structure decomposed into its coarse row and periodic decorations (thesis, Section 'Representation',
Shifts from positions), and expanded back into the atomic quotient graph. Atom order: the explicit atoms, then the
atoms of every block in the canonical order of its type."""

from typing import NamedTuple

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.crystal.fragments.ligand_decomposition import LigandDecomposition
from mofsolver.core.crystal.periodic.edge import PeriodicEdge
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.core.representation.coarse.row import MAX_ATOMS, MODEL_BONDS, CoarseRow

from .decorations import NO_SHIFT, Decorations
from .expansion_order import atom_elements, atom_offsets
from .ligand_translation import ligand_translation


class DepositedReference(NamedTuple):
    row: dict
    atomic_numbers: np.ndarray  # [N] in expansion order
    edges: list[PeriodicEdge]
    order: np.ndarray  # [N] record atom of every expanded atom
    positions: np.ndarray  # [N, 3] fractional, every ligand unwrapped (never an input of the generation)
    lattice: np.ndarray  # [3, 3]
    decorations: Decorations

    @classmethod
    def of(
        cls,
        record: dict,
        split: str,
        index: int,
        registry: LinkerRegistry,
        max_atoms: int = MAX_ATOMS,
        gauge: str = "minimax",
    ) -> "DepositedReference":
        """Raises ValueError(reason) for the structures the topology cache excludes."""
        record_edges = MODEL_BONDS.bonds(record)
        row = CoarseRow.build(record, split, index, max_atoms, registry, keep_geometry=False, edges=record_edges)
        ligands = LigandDecomposition(record["atom_type"], record_edges, organic_only=True)
        fractional = np.asarray(record["atom_frac_pos"], np.float64) % 1.0
        translations = np.zeros((len(fractional), 3), np.int64)  # g: offset of every atom's representative
        for ligand, atoms in enumerate(ligands.components):
            translations[atoms] = ligands.images[atoms] + ligand_translation(
                fractional, ligands.images, atoms, record_edges, ligands.membership, ligand, gauge
            )
        order, node_of_atom, position_in_node = cls.expansion(row, np.where(ligands.membership < 0)[0], len(fractional))
        new_index = np.empty(len(order), np.int64)
        new_index[order] = np.arange(len(order))
        edges = [
            (
                int(new_index[i]),
                int(new_index[j]),
                tuple(int(v) for v in np.asarray(s) + translations[i] - translations[j]),
            )
            for i, j, s in record_edges
        ]
        decorations = Decorations.of_reference(
            row, record_edges, translations, node_of_atom, position_in_node, registry
        )
        return cls(
            row,
            np.asarray(record["atom_type"], np.int64)[order],
            QuotientGraph.canonical_edges(edges),
            order,
            (fractional + translations)[order],
            np.asarray(record["lattice_matrix"], np.float64),
            decorations,
        )

    @staticmethod
    def expansion(row: dict, residual: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(record atom of every expanded atom, coarse node of every record atom, its position within the node)."""
        order, node_of_atom, position_in_node = [], np.full(count, -1, np.int64), np.full(count, -1, np.int64)
        for u, role in enumerate(row["role"]):
            atoms = row["block_atoms"][u] if role == ROLE_BLOCK else [residual[u]]
            for position, atom in enumerate(atoms):
                order.append(int(atom))
                node_of_atom[atom], position_in_node[atom] = u, position
        assert sorted(order) == list(range(count))
        return np.asarray(order, np.int64), node_of_atom, position_in_node


def expand(row: dict, decorations: Decorations, registry: LinkerRegistry) -> tuple[np.ndarray, list[PeriodicEdge]]:
    """Coarse nodes, decorations and the linker graphs -> the atomic quotient graph (elements [N], edges) in expansion
    order; no geometry is needed."""
    offsets, types = atom_offsets(row, registry), registry.types
    blocks = [u for u, role in enumerate(row["role"]) if role == ROLE_BLOCK]
    edges = [
        (offsets[u] + int(p), offsets[u] + int(q), NO_SHIFT)
        for u in blocks
        for p, q in types[row["block_id"][u]]["edges"]
    ]
    edges += [(i, j, tuple(s)) for i, j, shifts in decorations.atom_bonds(row, offsets, registry) for s in shifts]
    return atom_elements(row, registry), QuotientGraph.canonical_edges(edges)
