# pair_floors.py
"""Pair lists of the geometric refinement: a distance floor for every pair of atoms two bonds apart on different
bodies (the angle prior), and the repulsion of heavy core atoms on different bodies that are neither bonded nor two
bonds apart. The floors were checked against the 98 panel references (in-crystal geometry)."""

import numpy as np

from .bond_windows import DONOR_FLOOR, HYDROGEN, NEVER_BONDED_FLOOR, TAU


def one_three_floors(problem: object, neighbours: dict) -> dict[tuple[int, int], float]:
    """(a, b) -> floor of the placed pairs a < b bonded to a common atom c, on different bodies and not bonded."""
    vias = {}
    for c in range(problem.N):
        around = sorted(neighbours[c])
        for x, a in enumerate(around):
            for b in around[x + 1 :]:
                if problem.body[a] == problem.body[b] or (min(a, b), max(a, b)) in problem.all_pairs:
                    continue
                vias.setdefault((a, b), []).append(c)
    z, metal, floors = problem.z, problem.metal, {}
    for (a, b), centres in vias.items():
        if any(problem.sep(a, b, via=c) is None for c in centres):  # metal-H, second-shell metal-C
            floors[(a, b)] = NEVER_BONDED_FLOOR
        elif all(metal[c] for c in centres) and not (metal[a] or metal[b]) and z[a] != HYDROGEN and z[b] != HYDROGEN:
            floors[(a, b)] = max(DONOR_FLOOR, problem.sep(a, b))  # a donor pair through a metal only
        else:
            floors[(a, b)] = problem.sep(a, b)
    return {pair: floor for pair, floor in floors.items() if pair[0] in problem.pos and pair[1] in problem.pos}


def repulsion_pairs(problem: object, neighbours: dict, floors: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(core index i, core index j, minimum distance) of the repelled pairs."""
    body, radii = problem.body, problem.radii
    heavy = [a for a in problem.core if problem.z[a] != HYDROGEN or body[a] in problem.explicit]
    first, second, distance = [], [], []
    for x, a in enumerate(heavy):
        for b in heavy[x + 1 :]:
            if (
                body[a] == body[b]
                or b in neighbours[a]
                or (min(a, b), max(a, b)) in floors
                or (neighbours[a] & neighbours[b])
            ):
                continue
            first.append(problem.pos[a])
            second.append(problem.pos[b])
            distance.append(problem.sep(a, b) or TAU * (radii[a] + radii[b]))
    return np.asarray(first, int), np.asarray(second, int), np.asarray(distance)
