# cell_selection.py
"""The cells of a pattern ranked by figure of merit, de-duplicated, with the conventional cell of their own Bravais
lattice."""

import numpy as np
import spglib
from pymatgen.core import Lattice

from mofsolver.core.crystal.cell_metric import metric_from_vector
from mofsolver.core.crystal.cell_parameters import cell_parameters_from_metric

SAME_EDGE, SAME_ANGLE = 0.005, 0.5  # relative, degrees: two Niggli-reduced cells closer than this are one cell


class CellSelection:
    def __init__(self, symprec: float = 0.1, top: int = 10) -> None:
        self.symprec, self.top = symprec, top

    def select(self, candidates: list[dict], volume: float) -> list[dict]:
        """The first `top` distinct refined cells by decreasing figure of merit (ties: the earlier candidate), each with
        its conventional cell (spglib on the bare lattice), the number of lattice points in it, and its volume over
        `volume`."""
        ranked = sorted(
            enumerate(candidates), key=lambda item: (-(item[1]["fom"] if item[1]["fom"] is not None else -1e9), item[0])
        )
        cells, seen = [], []
        for _, candidate in ranked:
            if candidate.get("Gs") is None or candidate["fom"] is None:
                continue
            parameters = cell_parameters_from_metric(np.linalg.inv(metric_from_vector(candidate["Gs"]))).tolist()
            if not np.isfinite(parameters).all():
                continue
            reduced = self.niggli_parameters(parameters)
            if any(
                np.all(np.abs(reduced[:3] - s[:3]) / s[:3] < SAME_EDGE)
                and np.all(np.abs(reduced[3:] - s[3:]) < SAME_ANGLE)
                for s in seen
            ):
                continue
            seen.append(reduced)
            conventional, points = self.conventional(parameters)
            cells.append(
                dict(
                    cell=parameters,
                    fom=float(candidate["fom"]),
                    lat_ok=bool(candidate["lat_ok"]),
                    conv=conventional,
                    k=points,
                    conv_vol_ratio=float(Lattice.from_parameters(*conventional).volume / volume),
                )
            )
            if len(cells) == self.top:
                break
        return cells

    @staticmethod
    def niggli_parameters(parameters: list[float]) -> np.ndarray:
        reduced = Lattice.from_parameters(*parameters).get_niggli_reduced_lattice()
        return np.array(list(reduced.abc) + list(reduced.angles))  # [6]

    def conventional(self, parameters: list[float]) -> tuple[list[float], int]:
        """(conventional cell parameters, lattice points in the conventional cell); the cell itself when spglib
        fails."""
        lattice = Lattice.from_parameters(*parameters).matrix
        try:
            standard = spglib.standardize_cell(
                (lattice, [[0, 0, 0]], [1]), to_primitive=False, no_idealize=True, symprec=self.symprec
            )
        except Exception:  # noqa: BLE001
            standard = None
        if standard is None:
            return parameters, 1
        conventional = Lattice(np.asarray(standard[0]))
        return list(conventional.abc) + list(conventional.angles), int(len(standard[1]))
