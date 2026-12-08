# connectivity_restraint.py
"""Two-sided harmonic restraint of the restrained relaxation (thesis, Section 'Restrained Relaxation'), an ASE
calculator. Pull: a supplied bond longer than RT (r_i + r_j) on its `multiplicity` nearest images, E = k/2 (d - RT
(r_i + r_j))^2. Push: a pair that is not supplied and closer than the bonding distance of the perception plus 0.1 A,
E = k_rep/2 (d_min - d)^2; metal-H pairs are never pushed (never a bond in the perception)."""

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

STIFFNESS = {"stiff": 10.0, "soft": 2.0}  # eV / A^2
ONSET = {"stiff": 1.10, "soft": 1.15}  # the pull starts at ONSET x (r_i + r_j)
CUTOFF = 5.5  # angstrom


class ConnectivityRestraint(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        z: list[int],
        metal: list[bool],
        restraints: list[list],
        bonded: list[list[int]] = (),
        k_rep: float = 5.0,
        K_override: dict | None = None,  # noqa: N803
    ) -> None:
        """restraints: [i, j, 'stiff' | 'soft'] or [i, j, kind, multiplicity]; bonded: every supplied pair (never
        pushed); K_override: stiffness per kind replacing STIFFNESS."""
        super().__init__()
        z, metal = np.asarray(z), np.asarray(metal, bool)
        radii, n = covalent_radii[z], len(z)
        self.k_rep, stiffness = k_rep, STIFFNESS | (K_override or {})
        self.sup, self.sup_k, self.sup_rt = np.zeros((n, n), bool), np.zeros((n, n)), np.zeros((n, n))
        self.sup_mu = np.ones((n, n), int)
        for restraint in restraints:
            i, j, kind = restraint[:3]
            multiplicity = int(restraint[3]) if len(restraint) > 3 else 1
            for x, y in ((i, j), (j, i)):
                self.sup[x, y], self.sup_k[x, y] = True, stiffness[kind]
                self.sup_rt[x, y], self.sup_mu[x, y] = ONSET[kind] * (radii[i] + radii[j]), multiplicity
        never_pushed = self.sup.copy()
        for i, j in bonded:
            never_pushed[i, j] = never_pushed[j, i] = True
        with_metal = metal[:, None] | metal[None, :]
        self.dmin = radii[:, None] + radii[None, :] + np.where(with_metal, 0.75, 0.45) + 0.1
        metal_carbon = with_metal & ((z[:, None] == 6) | (z[None, :] == 6)) & ~(metal[:, None] & metal[None, :])
        self.dmin[metal_carbon] = 2.7
        metal_hydrogen = with_metal & ((z[:, None] == 1) | (z[None, :] == 1))
        self.push_ok = ~never_pushed & ~metal_hydrogen

    def calculate(
        self, atoms: object = None, properties: tuple = ("energy",), system_changes: list = all_changes
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        first, second, distance, vector = neighbor_list("ijdD", atoms, CUTOFF)
        keep = first < second
        first, second, distance, vector = first[keep], second[keep], distance[keep], vector[keep]
        unit = vector / np.maximum(distance, 1e-9)[:, None]
        energy, forces, virial = 0.0, np.zeros((len(atoms), 3)), np.zeros((3, 3))
        pushed = self.push_ok[first, second] & (distance < self.dmin[first, second])
        if pushed.any():
            i, j, d, u = first[pushed], second[pushed], distance[pushed], unit[pushed]
            g = self.k_rep * (self.dmin[i, j] - d)
            energy += 0.5 * (g**2).sum() / self.k_rep
            np.add.at(forces, i, -g[:, None] * u)
            np.add.at(forces, j, g[:, None] * u)
            virial -= np.einsum("p,pi,pj->ij", g * d, u, u)
        supplied = self.sup[first, second]
        if supplied.any():
            i, j, d, u = self.nearest_images(first[supplied], second[supplied], distance[supplied], unit[supplied])
            k, onset = self.sup_k[i, j], self.sup_rt[i, j]
            stretched = d > onset
            if stretched.any():
                g = k[stretched] * (d[stretched] - onset[stretched])
                energy += 0.5 * (k[stretched] * (d[stretched] - onset[stretched]) ** 2).sum()
                np.add.at(forces, i[stretched], g[:, None] * u[stretched])
                np.add.at(forces, j[stretched], -g[:, None] * u[stretched])
                virial += np.einsum("p,pi,pj->ij", g * d[stretched], u[stretched], u[stretched])
        sigma = virial / atoms.get_volume()
        stress = np.array([sigma[0, 0], sigma[1, 1], sigma[2, 2], sigma[1, 2], sigma[0, 2], sigma[0, 1]])
        self.results = {"energy": float(energy), "forces": forces, "stress": stress}

    def nearest_images(self, i: np.ndarray, j: np.ndarray, d: np.ndarray, u: np.ndarray) -> tuple:
        """The `multiplicity` nearest images of every supplied pair (mu = 1 unless the restraint carries one)."""
        order = np.lexsort((d, j, i))
        i, j, d, u = i[order], j[order], d[order], u[order]
        new = np.ones(len(i), bool)
        new[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1])
        start = np.maximum.accumulate(np.where(new, np.arange(len(i)), 0))
        first = np.arange(len(i)) - start < self.sup_mu[i, j]
        return i[first], j[first], d[first], u[first]
