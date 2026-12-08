# connectivity_rates.py
"""Connectivity columns of the tables (thesis, Section 'Uniqueness and Novelty'), from the coarse-graph certificates:
match, uniqueness, novelty and VSUN under connectivity equivalence, and the VSUN rates restricted to candidates with
intact linkers (validity alone allows rearranged linkers, and a rearranged linker changes the ligand labels, so that it
is topologically novel by construction)."""

from collections.abc import Sequence

import numpy as np

from mofsolver.utils.io.result_files import ResultFiles

from .slot_table import MAX_ENERGY_BELOW, SlotTable


class ConnectivityRates(SlotTable):
    def __init__(
        self,
        files: ResultFiles,
        targets: Sequence[int],
        k: int,
        reference_energy: dict[int, float],
        reference_certificate: dict[int, int | None],
        rwp_threshold: float,
        energy_threshold: float,
    ) -> None:
        super().__init__(files, targets, k, reference_energy, rwp_threshold, energy_threshold)
        self.reference_certificate = reference_certificate
        self.topology = files.by_slot("topo")

    def compute(self) -> dict | None:
        if not self.scores or not self.topology:
            return None
        energies = self.files.energies()
        certificate = {s: self.topology.get(s, {}).get("cert") for s in self.slots}
        pattern = {s: self.rwp(s) <= self.rwp_threshold for s in self.slots}
        valid = {s: bool(self.value(s, "valid")) for s in self.slots}
        novel = {s: bool(self.topology.get(s, {}).get("novel_topo")) for s in self.slots}
        intact = {s: bool(self.value(s, "ligands_intact")) for s in self.slots}
        stable = {}
        for s in self.slots:
            energy, reference = energies.get(s), self.reference_energy.get(s[0])
            stable[s] = bool(
                energy is not None
                and reference is not None
                and np.isfinite(energy)
                and reference - MAX_ENERGY_BELOW < energy <= reference + self.energy_threshold
                and self.value(s, "same_composition")
            )
        matched = {
            s: certificate[s] is not None and certificate[s] == self.reference_certificate.get(s[0]) for s in self.slots
        }

        def distinct(condition: dict[tuple[int, int], bool] | None = None) -> float:
            """Distinct certificates per slot among the candidates meeting the condition."""
            return sum(
                len(
                    {
                        certificate[(t, j)]
                        for j in range(self.k)
                        if certificate[(t, j)] is not None and (condition is None or condition[(t, j)])
                    }
                )
                for t in self.targets
            )

        vsn = {s: valid[s] and stable[s] and novel[s] for s in self.slots}
        unique = {row["target"]: row for row in self.files.rows("unique")}
        vsun_geometric_intact = 0
        for t in self.targets:
            groups = {int(j): g for j, g in unique.get(t, {}).get("groups", {}).items()}
            vsun_geometric_intact += len(
                {
                    groups[j]
                    for j in range(self.k)
                    if j in groups
                    and valid[(t, j)]
                    and stable[(t, j)]
                    and self.value((t, j), "novel")
                    and intact[(t, j)]
                }
            )
        n = len(self.slots)
        return dict(
            K=self.k,
            energy_done=len(energies),
            has_graph=sum(c is not None for c in certificate.values()) / n,
            VSUN_topo_lig=distinct({s: vsn[s] and intact[s] for s in self.slots}) / n,
            VSUN_lig=vsun_geometric_intact / n,
            topo=sum(matched.values()) / n,
            topo_1=self.at_1(matched.get),
            topo_K=self.at_k(matched.get),
            U_topo=float(
                np.mean(
                    [
                        len({certificate[(t, j)] for j in range(self.k) if certificate[(t, j)] is not None}) / self.k
                        for t in self.targets
                    ]
                )
            ),
            N_topo=sum(novel.values()) / n,
            VSUN_topo=distinct(vsn) / n,
            VSUNP_topo=distinct({s: vsn[s] and pattern[s] for s in self.slots}) / n,
        )
