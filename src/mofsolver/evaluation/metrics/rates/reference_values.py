# reference_values.py
"""Values of the deposited structures that the rates compare the candidates with: relaxed energies and coarse-graph
certificates of every target."""

from mofsolver.utils.io.result_files import ResultFiles


class ReferenceValues:
    def __init__(self, dataset: str, panel: str) -> None:
        self.files = ResultFiles(dataset, panel, "reference", "raw")

    def energies(self) -> dict[int, float]:
        """Relaxed energy of the deposited structure of every target."""
        return {target: energy for (target, _), energy in self.files.energies().items() if energy is not None}

    def certificates(self) -> dict[int, int | None]:
        return {row["target"]: row["cert"] for row in self.files.rows("topo")}
