# relaxed_energy.py
"""Energies with uMOF-MH (head r2scan+d4): single point and relaxation of the positions in the fixed cell (thesis,
Section 'Stability'). Needs the environment with mace-torch."""

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE

from mofsolver import paths

HEAD = "r2scan+d4"
CLASH_DISTANCE = 0.6  # A: a structure with a closer pair is not run
CONTACT_SEARCH = 1.0  # A


class RelaxedEnergy:
    """FIRE until the largest force is below `max_force` (eV/A), at most `steps` steps. Energies in eV/atom."""

    def __init__(self, device: str = "cuda", dtype: str = "float64", max_force: float = 0.05, steps: int = 300) -> None:
        self.calculator = self.mace_calculator(device, dtype)
        self.max_force, self.steps = max_force, steps

    @staticmethod
    def mace_calculator(device: str = "cuda", dtype: str = "float64") -> Calculator:
        from mace.calculators import MACECalculator

        return MACECalculator(model_paths=str(paths.UMOF_MH), device=device, default_dtype=dtype, head=HEAD)

    def run(self, atomic_numbers: Sequence[int], lattice: Sequence, fractional: Sequence) -> dict:
        assert np.shape(lattice) == (3, 3) and np.shape(fractional) == (len(atomic_numbers), 3)
        atoms = Atoms(numbers=atomic_numbers, scaled_positions=np.asarray(fractional) % 1.0, cell=lattice, pbc=True)
        n = len(atoms)
        if len(neighbor_list("d", atoms, CLASH_DISTANCE)):
            return dict(n=n, skipped_clash=True)
        atoms.calc = self.calculator
        single_point = atoms.get_potential_energy() / n
        optimiser = FIRE(atoms, logfile=None)
        converged = optimiser.run(fmax=self.max_force, steps=self.steps)
        largest_force = np.linalg.norm(atoms.get_forces(), axis=1).max()
        contacts = neighbor_list("d", atoms, CONTACT_SEARCH)
        return dict(
            n=n,
            e_sp=float(single_point),
            e_relax=float(atoms.get_potential_energy() / n),
            steps=int(optimiser.nsteps),
            converged=bool(converged),
            fmax=float(largest_force),
            dmin_relax=float(contacts.min()) if len(contacts) else None,
            frac_relax=(atoms.get_scaled_positions() % 1.0).round(6).tolist(),
        )
