# geometry_measurement.py
"""Geometric measurements of a structure against a supplied bond graph (thesis, Table 'Checks of the validity
criterion')."""

from collections import Counter, defaultdict

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, covalent_radii
from ase.neighborlist import neighbor_list

from mofsolver.core.chemistry.elements import metal_mask
from mofsolver.core.crystal.bonds.bond_geometry import angle, bond_class
from mofsolver.core.crystal.bonds.perceived_graph import PerceivedGraph
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph

ATOMIC_MASS_TO_GRAMS_PER_CM3 = 1.66053906660  # (g / mol) / A^3 -> g / cm^3
MIN_VOLUME_PER_ATOM = 0.5  # A^3
DEGENERATE_DISTANCE = 1e-6  # A: an atom and its own image at this distance coincide


class GeometryMeasurement:
    """Raw measurements, without thresholds. supplied_pairs: Counter {(i, j): multiplicity} with i <= j; ligand_of [N]:
    ligand of every atom (-1 for explicit atoms), for the angles inside ligands. A supplied bond of multiplicity mu is
    realised by the mu nearest images of the pair within `cutoff`."""

    def __init__(
        self,
        atomic_numbers: np.ndarray,
        lattice: np.ndarray,
        fractional: np.ndarray,
        supplied_pairs: Counter,
        ligand_of: np.ndarray | None = None,
        cutoff: float = 6.0,
    ) -> None:
        self.z = np.asarray(atomic_numbers)
        self.lattice, self.fractional = np.asarray(lattice, float), np.asarray(fractional, float)
        self.pairs, self.ligand_of, self.cutoff = supplied_pairs, ligand_of, cutoff
        assert self.lattice.shape == (3, 3) and self.fractional.shape == (len(self.z), 3)
        assert ligand_of is None or np.shape(ligand_of) == (len(self.z),)
        self.metal = metal_mask(self.z)  # [N]
        self.radii = covalent_radii[self.z]  # [N]

    def measure(self) -> dict:
        n = len(self.z)
        volume = abs(np.linalg.det(self.lattice)) if np.isfinite(self.lattice).all() else 0.0
        out = {"volume_per_atom": volume / n}
        if (
            not (np.isfinite(self.lattice).all() and np.isfinite(self.fractional).all())
            or volume < MIN_VOLUME_PER_ATOM * n
        ):
            return dict(out, degenerate=True)
        out["degenerate"] = False
        out["density"] = float(atomic_masses[self.z].sum() * ATOMIC_MASS_TO_GRAMS_PER_CM3 / volume)
        atoms = Atoms(numbers=self.z, scaled_positions=self.fractional % 1.0, cell=self.lattice, pbc=True)
        first, second, distances, vectors = neighbor_list("ijdD", atoms, self.cutoff)  # [P], [P], [P], [P, 3]
        bond_vectors = self._bond_lengths(first, second, distances, vectors, out)
        perceived = PerceivedGraph(self.z, self.lattice, self.fractional).edges
        self._agreement(perceived, out)
        out["min_metal_angle"] = self._min_metal_angle(bond_vectors)
        out["min_ligand_angle"] = self._min_ligand_angle(bond_vectors)
        out["min_nonbonded_ratio"] = self._min_nonbonded_ratio(first, second, distances)
        out["fragments_supplied"] = len(QuotientGraph(n, [(i, j, (0, 0, 0)) for (i, j) in self.pairs]).components())
        out["fragments_realised"] = len(QuotientGraph(n, [(i, j, (0, 0, 0)) for (i, j, _) in perceived]).components())
        out["realised_dim"] = QuotientGraph(n, perceived).connectivity_summary()["main_rank"]
        return out

    def _bond_lengths(
        self, first: np.ndarray, second: np.ndarray, distances: np.ndarray, vectors: np.ndarray, out: dict
    ) -> dict[int, list[tuple[int, np.ndarray]]]:
        """Range of d / (r_i + r_j) per bond class over the realised supplied bonds; returns the bond vectors of every
        atom."""
        near = defaultdict(list)  # (i, j) -> [(distance, vector)] over all images
        for i, j, d, v in zip(first, second, distances, vectors, strict=True):
            near[(int(i), int(j))].append((d, tuple(v)))
        ratios, bond_vectors, missing = defaultdict(list), defaultdict(list), 0
        for (i, j), multiplicity in self.pairs.items():
            images = sorted(near.get((i, j), []))
            missing += max(0, multiplicity - len(images))
            for d, v in images[:multiplicity]:
                ratios[bond_class(int(self.z[i]), int(self.z[j]), self.metal[i], self.metal[j])].append(
                    d / (self.radii[i] + self.radii[j])
                )
                bond_vectors[i].append((j, np.array(v)))
                bond_vectors[j].append((i, -np.array(v)))
        out["bond_ratio"] = {name: (float(min(values)), float(max(values))) for name, values in ratios.items()}
        out["bonds_beyond_cutoff"] = missing
        return bond_vectors

    def _agreement(self, perceived: list, out: dict) -> None:
        """Recall and precision of the supplied pairs in the perceived graph; metals whose coordination numbers
        differ."""
        supplied, realised = Counter(self.pairs), PerceivedGraph.pair_counts(perceived)
        common = sum((supplied & realised).values())
        out["pair_recall"] = common / max(1, sum(supplied.values()))
        out["pair_precision"] = common / max(1, sum(realised.values()))
        coordination = [Counter(), Counter()]
        for counts, table in zip(coordination, (supplied, realised), strict=True):
            for (i, j), multiplicity in table.items():
                counts[i] += multiplicity
                counts[j] += multiplicity
        out["cn_mismatch_metals"] = int(sum(coordination[0][m] != coordination[1][m] for m in np.where(self.metal)[0]))

    def _min_metal_angle(self, bond_vectors: dict) -> float | None:
        """Smallest donor-metal-donor angle; metal-metal contacts and side-on pairs of mutually bonded donors are
        excluded."""
        angles = []
        for m in np.where(self.metal)[0]:
            donors = [(j, v) for j, v in bond_vectors[m] if not self.metal[j]]
            for a in range(len(donors)):
                for b in range(a + 1, len(donors)):
                    if (min(donors[a][0], donors[b][0]), max(donors[a][0], donors[b][0])) in self.pairs:
                        continue
                    angles.append(angle(donors[a][1], donors[b][1]))
        return float(min(angles)) if angles else None

    def _min_ligand_angle(self, bond_vectors: dict) -> float | None:
        if self.ligand_of is None:
            return None
        ligand = np.asarray(self.ligand_of)
        angles = []
        for centre in range(len(self.z)):
            if ligand[centre] < 0:
                continue
            arms = [v for j, v in bond_vectors[centre] if ligand[j] == ligand[centre]]
            angles += [angle(arms[a], arms[b]) for a in range(len(arms)) for b in range(a + 1, len(arms))]
        return float(min(angles)) if angles else None

    def _min_nonbonded_ratio(self, first: np.ndarray, second: np.ndarray, distances: np.ndarray) -> float | None:
        """Smallest d / (r_i + r_j) over pairs that are neither 1-2 nor 1-3 neighbours in the supplied graph."""
        neighbours = defaultdict(set)
        for i, j in Counter(self.pairs):
            neighbours[i].add(j)
            neighbours[j].add(i)
        worst = np.inf
        for i, j, d in zip(first, second, distances, strict=True):
            i, j = int(i), int(j)
            if j in neighbours[i] or (neighbours[i] & neighbours[j]) or i == j and d < DEGENERATE_DISTANCE:
                continue
            worst = min(worst, d / (self.radii[i] + self.radii[j]))
        return float(worst) if np.isfinite(worst) else None
