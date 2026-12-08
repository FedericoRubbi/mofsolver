# placed_structure.py
"""A structure of a placement run after the geometric refinement."""

from typing import NamedTuple

import numpy as np

from mofsolver.assembly.placement.runs.panel_instance import PanelInstance
from mofsolver.core.representation.decoration.decorations import Decorations

from .placement_problem import PlacementProblem


class PlacedStructure(NamedTuple):
    identifier: str
    entry: dict
    instance: PanelInstance
    lattice: np.ndarray
    starts: np.ndarray | list  # core coordinates [S, n_core, 3], then all atoms per start
    decorations: Decorations
    problem: PlacementProblem
