# pattern_refinement.py
"""Refinement of one candidate against the pattern: at most `steps` FIRE steps on the uMOF-MH energy plus the
pattern term (and MOFSolver's connectivity restraint) in the fixed cell. Structures with an implausible volume or atoms
closer than 0.6 A pass through unchanged. Runs in the environment with mace-torch."""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.mixing import SumCalculator
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE

from .connectivity_restraint import ConnectivityRestraint
from .pattern_term import PXRDBias


class PatternRefinement:
    def __init__(self, potential: Calculator, lam: float, steps: int) -> None:
        self.potential, self.lam, self.steps = potential, lam, steps

    @staticmethod
    def unchanged(item: dict) -> list:
        return (np.asarray(item["frac"]) % 1.0).round(6).tolist()

    @staticmethod
    def restraint(item: dict) -> ConnectivityRestraint:
        constants = item.get("restraint") or {}
        stiffness = {kind: constants[f"K_{kind}"] for kind in ("soft", "stiff") if f"K_{kind}" in constants}
        return ConnectivityRestraint(
            item["z"],
            item["metal"],
            item["restraints"],
            bonded=item.get("bonded", []),
            k_rep=constants.get("k_rep", 5.0),
            K_override=stiffness,
        )

    def refine(self, item: dict) -> dict:
        """{key, rwp_start, rwp_end, steps, frac}, or {key, passthrough, frac (unchanged), error (if any)}."""
        result = {"key": item["key"]}
        try:
            lattice, z = np.asarray(item["lat"]), np.asarray(item["z"])
            atoms = Atoms(numbers=z, scaled_positions=np.asarray(item["frac"]) % 1.0, cell=lattice, pbc=True)
            volume = abs(np.linalg.det(lattice))
            if not (0.5 * len(z) <= volume <= 1e3 * len(z)) or len(neighbor_list("d", atoms, 0.6)):
                return result | {"passthrough": True, "frac": self.unchanged(item)}
            bias = PXRDBias(z, lattice, item["y"], self.lam, device="cuda")
            terms = [self.potential, bias]
            if "restraints" in item:  # MOFSolver: the connectivity restraint
                terms.append(self.restraint(item))
            atoms.calc = SumCalculator(terms)
            atoms.get_potential_energy()
            start = bias.last["rwp"]
            optimiser = FIRE(atoms, logfile=None)
            optimiser.run(fmax=0.05, steps=self.steps)
            atoms.get_potential_energy()
            frac = (atoms.get_scaled_positions() % 1.0).round(6).tolist()
            return result | {
                "rwp_start": start,
                "rwp_end": bias.last["rwp"],
                "steps": int(optimiser.nsteps),
                "frac": frac,
            }
        except Exception as error:  # noqa: BLE001  (the error is the result of the item, which passes through)
            return result | {"error": str(error)[:200], "frac": self.unchanged(item), "passthrough": True}
