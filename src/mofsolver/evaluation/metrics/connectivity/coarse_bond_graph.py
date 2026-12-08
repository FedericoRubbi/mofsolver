# coarse_bond_graph.py
"""Coarse bond graph of the connectivity criterion (thesis, Appendix 'The Evaluator', Coarse bond graph)."""

from collections.abc import Sequence

import numpy as np

from mofsolver.core.crystal.bonds.distance_bond_rule import DistanceBondRule
from mofsolver.core.crystal.fragments.ligand_decomposition import LigandDecomposition
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph
from mofsolver.core.crystal.structure import Structure
from mofsolver.core.graphs.coloured_graph import ColouredGraph

LIGAND_TYPE_BUCKETS = 8192


class CoarseBondGraph:
    """Bonds of the plain distance rule are cut at the metals; every connected component of non-metal atoms becomes one
    node labelled by the canonical certificate of its element-coloured graph (nauty), every metal a node labelled by its
    element, and two nodes are adjacent when a bond joins them in any pair of images.

    Nodes: the explicit atoms first (z > 0), then the ligands (z = 0, ligand_instance >= 0). A structure with an atom
    bonded to its own image or a ligand bonded to its own image has no coarse graph (ValueError with the reason).
    """

    def __init__(self, atomic_numbers: Sequence[int], lattice: np.ndarray, fractional: np.ndarray) -> None:
        atom_z = np.asarray(atomic_numbers, np.int64)
        record = dict(
            atom_type=atom_z,
            lattice_matrix=np.asarray(lattice, np.float64),
            atom_frac_pos=np.asarray(fractional, np.float64),
        )
        assert (
            atom_z.ndim == 1
            and record["lattice_matrix"].shape == (3, 3)
            and record["atom_frac_pos"].shape == (len(atom_z), 3)
        )
        edges = QuotientGraph.canonical_edges(DistanceBondRule().bonds(Structure.from_record(record).to_atoms()))
        if any(i == j for i, j, _ in edges):
            raise ValueError("periodic_self_edge")
        ligands = LigandDecomposition(atom_z, edges)
        lattice = record["lattice_matrix"]
        if (
            not np.isfinite(lattice).all()
            or not np.isfinite(record["atom_frac_pos"]).all()
            or np.linalg.det(lattice) <= 0
        ):
            raise ValueError("invalid_geometry")
        residual = np.where(ligands.membership < 0)[0]  # [R] atoms that stay explicit nodes
        n = len(residual) + len(ligands.components)
        self.z = np.zeros(n, np.int64)  # [n], 0 marks a ligand
        self.z[: len(residual)] = atom_z[residual]
        self.ligand_instance = np.full(n, -1, np.int64)  # [n]
        self.ligand_instance[len(residual) :] = np.arange(len(ligands.components), dtype=np.int64)
        self.ligand_type = np.zeros(n, np.int64)  # [n] certificate bucket 1..8192 of a ligand
        self.ligand_cert = np.zeros(n, np.uint64)  # [n] 64-bit certificate of a ligand
        coarse_of = np.empty(len(atom_z), np.int64)  # [N] node of every atom
        coarse_of[residual] = np.arange(len(residual), dtype=np.int64)
        bonded = {(i, j) for i, j, _ in edges} | {(j, i) for i, j, _ in edges}
        for k, component in enumerate(ligands.components):
            node = len(residual) + k
            coarse_of[component] = node
            local = {atom: position for position, atom in enumerate(component)}
            internal = [(local[i], local[j]) for i in component for j in component if i < j and (i, j) in bonded]
            certificate = ColouredGraph(atom_z[component], internal).certificate_hash()
            self.ligand_type[node], self.ligand_cert[node] = certificate % LIGAND_TYPE_BUCKETS + 1, certificate
        self.adjacency = np.zeros((n, n), np.int8)  # [n, n]
        for i, j, _ in edges:
            u, v = int(coarse_of[i]), int(coarse_of[j])
            if u != v:
                self.adjacency[u, v] = self.adjacency[v, u] = 1
        labels = [
            ("R", int(self.z[i])) if self.ligand_instance[i] < 0 else ("L", int(self.ligand_cert[i])) for i in range(n)
        ]
        self.graph_cert = ColouredGraph(
            labels, zip(*np.nonzero(np.triu(self.adjacency, 1)), strict=True)
        ).labelled_hash()
