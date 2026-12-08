# validity.py
"""Validity of a candidate (thesis, Appendix 'The Evaluator'). The bond graph is perceived from the candidate itself and
judged with fixed thresholds (validity_thresholds.json):

  (a) bond lengths, angles at metals, angles inside linkers;
  (b) density, clashes, no pair closer than 0.6 A, no atom with more non-metal neighbours than H and halogens 1,
      O 2, C 4, N 4;
  (c) no more connected pieces than the deposited structure.

valid = (a) and (b) and (c). `ligands_intact`: the multiset of carbon-bearing non-metal components (Weisfeiler-Lehman
hashes of their element-labelled graphs) equals that of the deposited structure.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from mofsolver.core.chemistry.elements import MONOVALENT, metal_mask
from mofsolver.core.crystal.bonds.perceived_graph import PerceivedGraph
from mofsolver.evaluation.benchmark.candidate_structure import CandidateStructure

from .geometry_judgement import judge
from .geometry_measurement import GeometryMeasurement

THRESHOLDS = json.loads(Path(__file__).with_name("validity_thresholds.json").read_text())
MIN_PAIR = 0.6  # A
MAX_NONMETAL_NEIGHBOURS = {1: 1, 9: 1, 17: 1, 35: 1, 53: 1, 8: 2, 6: 4, 7: 4}  # more means overlapping atoms
DEGENERATE = dict(
    degenerate=True,
    a_bonds=False,
    b_clash=False,
    b_clash_lenient=False,
    b_clash_mono=False,
    fragments=None,
    organic=None,
)


class Validity:
    def __init__(self, thresholds: dict = THRESHOLDS) -> None:
        self.thresholds = thresholds

    def score(self, atomic_numbers: np.ndarray, lattice: np.ndarray, fractional: np.ndarray) -> dict:
        """Measurements and per-criterion booleans, before the comparison (c) with the deposited structure."""
        z = np.asarray(atomic_numbers, np.int64)
        lattice, fractional = np.asarray(lattice, np.float64), np.asarray(fractional, np.float64) % 1.0
        n = len(z)
        assert lattice.shape == (3, 3) and fractional.shape == (n, 3)
        if not np.isfinite(lattice).all() or not np.isfinite(fractional).all() or abs(np.linalg.det(lattice)) < 0.5 * n:
            return dict(n=n, **DEGENERATE)
        if np.linalg.det(lattice) < 0:
            lattice, fractional = CandidateStructure(z, lattice, fractional).right_handed()
            fractional[:, 2] %= 1.0
        edges = PerceivedGraph(z, lattice, fractional).edges
        pairs = PerceivedGraph.pair_counts(edges)
        metal = metal_mask(z)  # [N]
        measured = GeometryMeasurement(
            z, lattice, fractional, pairs, ligand_of=PerceivedGraph.nonmetal_components(n, pairs, metal)
        ).measure()
        if measured.get("degenerate"):
            return dict(n=n, **DEGENERATE)
        checks = judge(measured, self.thresholds)
        neighbours = defaultdict(set)
        for a, b in pairs:
            if a != b and not metal[a] and not metal[b]:
                neighbours[a].add(b)
                neighbours[b].add(a)
        overcoordinated = sum(1 for a in range(n) if int(z[a]) in MONOVALENT and len(neighbours[a]) > 1)
        overbonded = sum(1 for a in range(n) if len(neighbours[a]) > MAX_NONMETAL_NEIGHBOURS.get(int(z[a]), 99))
        closest = self.min_pair_distance(z, lattice, fractional)
        out = dict(
            n=n,
            degenerate=False,
            density=measured["density"],
            min_pair=closest,
            min_nonbonded_ratio=measured["min_nonbonded_ratio"],
            min_metal_angle=measured["min_metal_angle"],
            min_ligand_angle=measured["min_ligand_angle"],
            bond_ratio=measured["bond_ratio"],
            fragments=int(measured["fragments_realised"]),
            dim=measured.get("realised_dim"),
            n_bonds=int(sum(pairs.values())),
            isolated=int(sum(1 for a in range(n) if not any(a in p for p in pairs))),
            chk_bond_lengths=bool(checks["bond_lengths"]),
            chk_metal_angle=bool(
                measured["min_metal_angle"] is None or measured["min_metal_angle"] >= self.thresholds["min_metal_angle"]
            ),
            chk_ligand_angles=bool(checks["ligand_angles"]),
            chk_cell=bool(checks["cell"]),
            chk_clashes=bool(checks["clashes"]),
            chk_min_pair=bool(closest >= MIN_PAIR),
            n_overcoordinated_monovalent=int(overcoordinated),
            chk_monovalent=bool(overcoordinated == 0),
            n_overbonded=int(overbonded),
            chk_overbonded=bool(overbonded == 0),
            organic=PerceivedGraph.organic_hashes(z, pairs, metal),
        )
        out["a_bonds"] = out["chk_bond_lengths"] and out["chk_metal_angle"] and out["chk_ligand_angles"]
        out["b_clash_lenient"] = out["chk_cell"] and out["chk_clashes"] and out["chk_min_pair"]
        out["b_clash_mono"] = out["b_clash_lenient"] and out["chk_monovalent"]
        out["b_clash"] = out["b_clash_lenient"] and out["chk_overbonded"]
        return out

    @staticmethod
    def verdict(candidate: dict, reference: dict) -> dict:
        """The candidate's criteria combined with its reference: (c) and the ligands-intact diagnostic."""
        if candidate.get("degenerate"):
            return dict(
                a_bonds=False,
                b_clash=False,
                c_fragments=False,
                valid=False,
                valid_lenient=False,
                valid_mono=False,
                ligands_intact=False,
            )
        fragments_ok = reference.get("fragments") is not None and candidate["fragments"] <= reference["fragments"]
        a_bonds = candidate["a_bonds"]
        return dict(
            a_bonds=a_bonds,
            b_clash=candidate["b_clash"],
            c_fragments=bool(fragments_ok),
            valid=bool(a_bonds and candidate["b_clash"] and fragments_ok),
            valid_lenient=bool(a_bonds and candidate["b_clash_lenient"] and fragments_ok),
            valid_mono=bool(a_bonds and candidate["b_clash_mono"] and fragments_ok),
            ligands_intact=reference.get("organic") is not None and candidate["organic"] == reference["organic"],
        )

    @staticmethod
    def min_pair_distance(z: np.ndarray, lattice: np.ndarray, fractional: np.ndarray, cutoff: float = 1.0) -> float:
        atoms = Atoms(numbers=z, scaled_positions=np.asarray(fractional) % 1.0, cell=lattice, pbc=True)
        distances = neighbor_list("d", atoms, cutoff)
        return float(distances.min()) if len(distances) else float("inf")
