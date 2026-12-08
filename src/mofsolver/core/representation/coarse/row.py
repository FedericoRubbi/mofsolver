# row.py
"""Coarse representation of a structure (thesis, Section 'Representation'): metals and explicit inorganic atoms are
nodes, every linker copy is one block node, and a contact between a metal and a block is a channel over the candidate
donors of its type (rank K - 1, the wildcard, for a contact through another atom)."""

import numpy as np

from mofsolver.core.chemistry.elements import is_metal
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.crystal.bonds.model_bonds import ModelBondPerception
from mofsolver.core.crystal.cell_parameters import cell_parameters
from mofsolver.core.crystal.fragments.ligand_decomposition import LigandDecomposition
from mofsolver.core.graphs.coloured_graph import ColouredGraph

from .blocks import coarse_block
from .contacts import contacts, pair_masks
from .roles import ROLE_BLOCK, ROLE_INORGANIC, ROLE_METAL

MODEL_BONDS = ModelBondPerception()
MAX_ATOMS = 256


class CoarseRow:
    """A row is a dict (the format of the cache files <split>.npy); `build` raises ValueError(reason) for the
    structures the cache excludes."""

    @staticmethod
    def build(
        record: dict,
        split: str,
        index: int,
        max_atoms: int = MAX_ATOMS,
        registry: LinkerRegistry | None = None,
        keep_geometry: bool = True,
        edges: list | None = None,
    ) -> dict:
        """edges: the bonds of the record when already perceived (ModelBondPerception otherwise)."""
        atomic_numbers = np.asarray(record["atom_type"], np.int64)
        if len(atomic_numbers) > max_atoms:
            raise ValueError("max_atoms")
        edges = MODEL_BONDS.bonds(record) if edges is None else edges
        if any(i == j for i, j, _ in edges):
            raise ValueError("periodic_self_edge")
        ligands = LigandDecomposition(record["atom_type"], edges, organic_only=True)
        lattice = np.asarray(record["lattice_matrix"], np.float64)
        fractional = np.asarray(record["atom_frac_pos"], np.float64) % 1.0
        if not np.isfinite(lattice).all() or not np.isfinite(fractional).all() or np.linalg.det(lattice) <= 0:
            raise ValueError("invalid_geometry")
        pairs = sorted({(min(i, j), max(i, j)) for i, j, _ in edges})
        residual = np.where(ligands.membership < 0)[0]
        count, first_block = len(residual) + len(ligands.components), len(residual)
        z = np.zeros(count, np.int64)
        z[:first_block] = atomic_numbers[residual]
        metal = np.array([is_metal(v) for v in atomic_numbers])
        role = np.full(count, ROLE_BLOCK, np.int64)
        role[:first_block] = np.where(metal[residual], ROLE_METAL, ROLE_INORGANIC)
        ligand_instance = np.full(count, -1, np.int64)
        ligand_instance[first_block:] = np.arange(len(ligands.components))
        block_size, channel_counts = np.ones(count, np.int64), np.zeros(count, np.int64)
        block_id, block_atoms, candidates, block_xyz = [""] * count, [None] * count, [None] * count, [None] * count
        frac = np.zeros((count, 3), np.float64)
        frac[:first_block] = fractional[residual]
        node_of = np.empty(len(atomic_numbers), np.int64)
        node_of[residual] = np.arange(first_block)
        registry = registry if registry is not None else LinkerRegistry()
        for instance, component in enumerate(ligands.components):
            node = first_block + instance
            node_of[component] = node
            block = coarse_block(
                component,
                atomic_numbers,
                pairs,
                fractional,
                ligands.images,
                lattice,
                registry,
                f"{split}:{index}",
                keep_geometry,
            )
            block_id[node], block_atoms[node], candidates[node] = block.type_id, block.atoms, block.candidates
            channel_counts[node], block_size[node], frac[node], block_xyz[node] = (
                block.channel_count,
                len(component),
                block.centroid,
                block.heavy_positions,
            )
        adjacency, channels, wildcard_pairs, wildcard_only = contacts(pairs, node_of, role, candidates, channel_counts)
        fixed, free, metal_block = pair_masks(role)
        labels = [("R", int(z[i])) if role[i] != ROLE_BLOCK else ("L", block_id[i]) for i in range(count)]
        coarse_edges = list(zip(*np.nonzero(np.triu(adjacency, 1)), strict=True))
        net_labels = [(a, b) if a == "R" else ("L", 0) for a, b in labels]
        return {
            "sample_id": f"{split}:{index}",
            "split": split,
            "filename": record.get("filename", ""),
            "bond_version": MODEL_BONDS.version,
            "z": z,
            "role": role,
            "ligand_instance": ligand_instance,
            "block_size": block_size,
            "block_K": channel_counts,
            "block_id": np.asarray(block_id, dtype=object),
            "block_atoms": np.asarray(block_atoms, dtype=object),
            "cand_atoms": np.asarray(candidates, dtype=object),
            "block_xyz": np.asarray(block_xyz, dtype=object) if keep_geometry else None,
            "graph_cert": ColouredGraph(labels, coarse_edges).labelled_hash(),
            "net_cert": ColouredGraph(net_labels, coarse_edges).labelled_hash(),
            "frac": np.mod(frac.astype(np.float32), np.float32(1.0)),
            "lattice": lattice.astype(np.float32),
            "cell_true": cell_parameters(lattice).astype(np.float32),
            "adjacency": adjacency,
            "fixed_mask": fixed,
            "fixed_value": np.where(fixed, adjacency, 0).astype(np.int8),
            "free_mask": free,
            "mb_mask": metal_block,
            "chan_pos": np.asarray(sorted(channels), np.int32).reshape(-1, 3),
            "n_wildcard_pairs": len(wildcard_pairs),
            "n_wildcard_only": len(wildcard_only),
            "atomic_unreachable": bool(wildcard_only),
            "atom_z": atomic_numbers.astype(np.int16),
            "atom_node": node_of.astype(np.int32),
            "atomic_bonds": np.asarray(pairs, np.int32).reshape(-1, 2),
            "atomic_nodes": len(atomic_numbers),
            "inorganic_atom": (role == ROLE_INORGANIC),
            "n_inorganic_atoms": int((role == ROLE_INORGANIC).sum()),
            "representation": "organic_block",
            "inventory_source": "oracle_organic_components",
        }
