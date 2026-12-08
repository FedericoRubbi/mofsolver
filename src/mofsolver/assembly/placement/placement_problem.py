# placement_problem.py
"""Static description of one structure for the geometric refinement: atoms in expansion order, rigid bodies (a linker,
or a single explicit atom), the supplied bonds with their windows, and the pair lists of the floors and of the
repulsion. Placed atoms are the explicit atoms and the heavy atoms of the linkers (the core); linker hydrogens are
regrown afterwards."""

import collections
from functools import lru_cache

import numpy as np
from ase.data import covalent_radii

from mofsolver import paths
from mofsolver.core.chemistry.conformers.conformer_table import ConformerTable
from mofsolver.core.chemistry.elements import metal_mask
from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.representation.coarse.roles import ROLE_BLOCK
from mofsolver.core.representation.decoration.decorations import Decorations
from mofsolver.core.representation.decoration.expansion_order import atom_elements, atom_offsets

from .bond_windows import BOND_WINDOWS, TAU, bond_class, separation
from .pair_floors import one_three_floors, repulsion_pairs


@lru_cache(maxsize=1)
def dataset_conformers() -> ConformerTable:
    return ConformerTable.load([paths.cache() / "conformers.npz"])


class PlacementProblem:
    def __init__(self, row: dict, decorations: Decorations, registry: LinkerRegistry) -> None:
        self.row, self.registry = row, registry
        types = registry.types
        self.offset, self.z = atom_offsets(row, registry), atom_elements(row, registry)
        self.N = len(self.z)  # noqa: N815
        self.explicit = [u for u, role in enumerate(row["role"]) if role != ROLE_BLOCK]
        self.blocks = [u for u, role in enumerate(row["role"]) if role == ROLE_BLOCK]
        self.heavy = {u: list(types[row["block_id"][u]]["heavy"]) for u in self.blocks}
        conformers = dataset_conformers().entries
        self.n_conf = {
            u: conformers[row["block_id"][u]].n_conformers if row["block_id"][u] in conformers else 0
            for u in self.blocks
        }
        self.ok = all(self.n_conf[u] > 0 for u in self.blocks)
        core = [self.offset[u] for u in self.explicit] + [
            self.offset[u] + p for u in self.blocks for p in self.heavy[u]
        ]
        self.core = np.asarray(sorted(core))
        self.pos = {atom: k for k, atom in enumerate(self.core)}
        self.body = np.full(self.N, -1)
        for u in self.explicit:
            self.body[self.offset[u]] = u
        for u in self.blocks:
            self.body[self.offset[u] : self.offset[u] + len(types[row["block_id"][u]]["z"])] = u
        self.metal, self.radii = metal_mask(self.z), covalent_radii[self.z]
        self.bonds = [(i, j, len(shifts)) for i, j, shifts in decorations.atom_bonds(row, self.offset, registry)]
        self.bond_windows()
        self.all_pairs = collections.Counter()  # every supplied bond, also inside the linkers
        for i, j, multiplicity in self.bonds:
            self.all_pairs[(min(i, j), max(i, j))] += multiplicity
        for u in self.blocks:
            for p, q in types[row["block_id"][u]]["edges"]:
                self.all_pairs[(self.offset[u] + p, self.offset[u] + q)] += 1
        neighbours = collections.defaultdict(set)
        for i, j in self.all_pairs:
            neighbours[i].add(j)
            neighbours[j].add(i)
        floors = one_three_floors(self, neighbours)
        self.d13, self.d13_floor = sorted(floors), np.asarray([floors[pair] for pair in sorted(floors)])
        self.rep_i, self.rep_j, self.rep_r = repulsion_pairs(self, neighbours, floors)

    def bond_windows(self) -> None:
        """bond_lo, bond_hi [bonds]: the window of every supplied bond; bond_sep: the separation of its other images."""
        windows = [BOND_WINDOWS[bond_class(self.metal, i, j)] for i, j, _ in self.bonds]
        sums = [self.radii[i] + self.radii[j] for i, j, _ in self.bonds]
        self.bond_lo = np.asarray([low * total for (low, _), total in zip(windows, sums, strict=True)])
        self.bond_hi = np.asarray([high * total for (_, high), total in zip(windows, sums, strict=True)])
        self.bond_sep = np.asarray(
            [self.sep(i, j) or TAU * total for (i, j, _), total in zip(self.bonds, sums, strict=True)]
        )

    def sep(self, a: int, b: int, via: int | None = None) -> float | None:
        return separation(self.z, self.metal, self.radii, a, b, via)

    def conformer(self, u: int, index: int) -> np.ndarray:
        """[heavy, 3] Cartesian coordinates of conformer `index` of block u, centred."""
        coordinates = dataset_conformers().coordinates(self.row["block_id"][u])[index].astype(np.float64)
        return coordinates - coordinates.mean(0)
