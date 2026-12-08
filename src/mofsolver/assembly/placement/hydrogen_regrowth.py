# hydrogen_regrowth.py
"""Regrowth of the linker hydrogens on the placed core: the bond length is the sum of the covalent radii, the direction
the one of 256 on a Fibonacci sphere that keeps 1 angstrom from every placed atom (any image) and is farthest in angle
from the bonds the parent already has; otherwise the direction of the largest clearance."""

import collections
import itertools

import numpy as np
from ase.data import covalent_radii

from .placement_problem import PlacementProblem

CLASH = 1.0  # angstrom
DIRECTIONS = 256


def fibonacci_sphere(count: int = DIRECTIONS) -> np.ndarray:
    """[count, 3] unit vectors spread evenly over the sphere."""
    golden = (1 + 5**0.5) / 2
    index = np.arange(count) + 0.5
    polar, azimuth = np.arccos(1 - 2 * index / count), 2 * np.pi * index / golden
    return np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], -1)


def hydrogen_parents(problem: PlacementProblem) -> list[tuple[int, int]]:
    """(hydrogen, its parent) of every linker hydrogen in expansion order. The heavy-atom neighbour is preferred:
    some linker graphs of experimental structures (285 types) contain H-H bonds of disordered hydrogens."""
    pairs = []
    for u in problem.blocks:
        linker = problem.registry.types[problem.row["block_id"][u]]
        for p, element in enumerate(linker["z"]):
            if element != 1:
                continue
            neighbours = [q if a == p else a for a, q in linker["edges"] if p in (a, q)]
            parent = next((q for q in neighbours if linker["z"][q] != 1), neighbours[0])
            pairs.append((problem.offset[u] + p, problem.offset[u] + parent))
    return pairs


def regrow(
    z: np.ndarray, lattice: np.ndarray, core: list, core_fractional: np.ndarray, removal: list, edges: list
) -> tuple:
    """Places every removed atom, children in the order of `removal` reversed. -> (wrapped fractional coordinates of
    all atoms [N, 3], counts)."""
    cell, z = np.asarray(lattice, float), np.asarray(z)
    cartesian = np.full((len(z), 3), np.nan)
    cartesian[np.asarray(core)] = (np.asarray(core_fractional) % 1.0) @ cell
    images = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ cell  # [27, 3]
    directions, counts = fibonacci_sphere(), {"regrown": len(removal), "clash_free": 0, "fallback": 0, "isolated": 0}
    bonds = collections.defaultdict(list)  # atom -> unit vectors of its placed bonds
    for i, j, _ in edges:  # bonds inside the core, to the nearest image of the neighbour
        if not (np.isnan(cartesian[i]).any() or np.isnan(cartesian[j]).any()):
            for a, b in ((i, j), (j, i)):
                delta = cartesian[b] + images - cartesian[a]
                vector = delta[np.argmin((delta**2).sum(1))]
                bonds[a].append(vector / (np.linalg.norm(vector) + 1e-12))
    for child, parent in reversed(removal):
        if parent is None:  # an isolated atom (none in the eligible population)
            cartesian[child] = np.random.default_rng(child).random(3) @ cell
            counts["isolated"] += 1
            continue
        candidates = cartesian[parent] + (covalent_radii[z[child]] + covalent_radii[z[parent]]) * directions  # [K, 3]
        others = np.where(~np.isnan(cartesian[:, 0]))[0]
        others = others[others != parent]
        placed = (cartesian[others][:, None, :] + images[None]).reshape(-1, 3)
        clearance = (
            np.sqrt(((candidates[:, None, :] - placed[None]) ** 2).sum(-1)).min(1)
            if len(placed)
            else np.full(len(candidates), 9.0)
        )
        existing = np.asarray(bonds[parent]) if bonds[parent] else np.zeros((0, 3))
        angle = (
            np.arccos(np.clip(directions @ existing.T, -1, 1)).min(1)
            if len(existing)
            else np.full(len(directions), np.pi)
        )
        free = clearance >= CLASH
        if free.any():
            k = int(np.argmax(np.where(free, angle, -1)))
            counts["clash_free"] += 1
        else:
            k = int(np.argmax(clearance))
            counts["fallback"] += 1
        cartesian[child] = candidates[k]
        bonds[parent].append(directions[k])
        bonds[child].append(-directions[k])
    return (cartesian @ np.linalg.inv(cell)) % 1.0, counts


def full_structure(problem: PlacementProblem, lattice: np.ndarray, core_fractional: np.ndarray) -> tuple:
    """Core coordinates -> (all atoms in expansion order [N, 3], regrowth counts)."""
    edges = [(i, j, (0, 0, 0)) for i, j in problem.all_pairs]
    return regrow(problem.z, lattice, list(problem.core), core_fractional, hydrogen_parents(problem)[::-1], edges)
