# pose_fit.py
"""Points -> rigid poses (thesis, Section 'From Points to Atoms', Linker poses): the donors are unwrapped around the
centroid of their block, every conformer is fitted by Kabsch, and the one with the lowest residual is kept."""

import numpy as np

from mofsolver.core.chemistry.linkers.linker_registry import LinkerRegistry
from mofsolver.core.geometry.kabsch import kabsch
from mofsolver.core.geometry.quaternion import rotation_to_quaternion
from mofsolver.core.representation.decoration.expansion_order import node_points

from .placement_problem import PlacementProblem


def donor_heavy_index(registry: LinkerRegistry, block_id: str) -> list[int]:
    """The heavy-atom index (conformer row) of each candidate rank of a linker type."""
    linker = registry.types[block_id]
    heavy = list(linker["heavy"])
    return [heavy.index(int(p)) for p in linker["cand"]]


def reference_points(problem: PlacementProblem, positions: np.ndarray) -> dict:
    """{explicit [ne, 3], centroid [nb, 3], donors: [K - 1, 3] per block}, fractional and not wrapped, from the
    reference positions in expansion order with the linkers unwrapped."""
    points, donors = node_points(problem.row, np.asarray(positions, float), problem.registry)
    return {"explicit": points[problem.explicit], "centroid": points[problem.blocks], "donors": donors}


def fit_block(
    problem: PlacementProblem, u: int, centroid: np.ndarray, donors: np.ndarray, lattice: np.ndarray
) -> tuple:
    """(conformer, R, rmsd, number of points) of block u from its centroid and donor points (fractional)."""
    offsets = np.asarray(donors, float).reshape(-1, 3) - np.asarray(centroid, float)
    offsets = offsets - np.round(offsets)  # the donors unwrapped around the centroid
    target = np.vstack([np.zeros((1, 3)), offsets @ np.asarray(lattice, float)])  # the centroid at the origin
    index = donor_heavy_index(problem.registry, problem.row["block_id"][u])
    best = None
    for conformer in range(problem.n_conf[u]):
        source = np.vstack([np.zeros((1, 3)), problem.conformer(u, conformer)[index]])
        rotation, rmsd = kabsch(source, target)
        if best is None or rmsd < best[2]:
            best = (conformer, rotation, rmsd)
    return (*best, len(index) + 1)


def points_to_init(problem: PlacementProblem, lattice: np.ndarray, point_sets: list[dict]) -> tuple:
    """S point sets (reference_points layout) -> (start of geometric_refinement.place, conformers [S, nb], fit RMSD
    [S, nb])."""
    starts, blocks = len(point_sets), len(problem.blocks)
    explicit = np.stack([np.asarray(points["explicit"], float).reshape(-1, 3) for points in point_sets])
    centres, quaternions = np.zeros((starts, blocks, 3)), np.zeros((starts, blocks, 4))
    conformers, residuals = np.zeros((starts, blocks), int), np.zeros((starts, blocks))
    for s, points in enumerate(point_sets):
        for b, u in enumerate(problem.blocks):
            conformer, rotation, rmsd, _ = fit_block(problem, u, points["centroid"][b], points["donors"][b], lattice)
            centres[s, b] = np.asarray(points["centroid"][b]) % 1.0
            quaternions[s, b], conformers[s, b], residuals[s, b] = rotation_to_quaternion(rotation), conformer, rmsd
    return {"explicit": explicit % 1.0, "centre": centres, "quat": quaternions}, conformers, residuals


def points_of_sample(problem: PlacementProblem, points: np.ndarray) -> dict:
    """Points of Topology MiDi (the coarse nodes, then the donor points by block and rank) -> the layout of
    reference_points."""
    points, row = np.asarray(points, float), problem.row
    starts = np.cumsum([len(row["role"])] + [int(row["block_K"][u]) - 1 for u in problem.blocks])
    donors = [points[starts[b] : starts[b + 1]].reshape(-1, 3) for b in range(len(problem.blocks))]
    return {
        "explicit": points[problem.explicit].reshape(-1, 3),
        "centroid": points[problem.blocks].reshape(-1, 3),
        "donors": donors,
    }
