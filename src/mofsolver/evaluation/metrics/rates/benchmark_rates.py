# benchmark_rates.py
"""Rates of one method and stage (thesis, Chapter 'Problem Formulation and Evaluation'). @1, @K and the per-slot
rates as in SlotTable.

    S (stability)  relaxed energy at most 100 meV/atom above the relaxed deposited structure and less than 1 eV/atom
                   below it, for candidates with the composition of the target;
    VSUN           distinct (uniqueness group) valid, stable and novel candidates per slot; VSUN+P those that also
                   match the pattern (Rwp <= 0.2).
"""

from collections.abc import Callable

import numpy as np

from .slot_table import MAX_ENERGY_BELOW, Slot, SlotTable


class BenchmarkRates(SlotTable):
    def energy_differences(self, energies: dict[Slot, float | None]) -> dict[Slot, float]:
        """E - E_reference in eV/atom; comparable only for the composition of the reference (an off-composition
        candidate, as Xrd2MOF assembles building blocks, has no stability verdict)."""
        out = {}
        for slot in self.slots:
            energy, reference = energies.get(slot), self.reference_energy.get(slot[0])
            if (
                energy is None
                or reference is None
                or not np.isfinite(energy)
                or not self.value(slot, "same_composition")
            ):
                continue
            if energy > reference - MAX_ENERGY_BELOW:
                out[slot] = energy - reference
        return out

    def compute(self) -> dict | None:
        if not self.scores:
            return None
        unique = {row["target"]: row for row in self.files.rows("unique")}
        energies = self.files.energies()
        pattern = {s: self.rwp(s) <= self.rwp_threshold for s in self.slots}
        valid = {s: bool(self.value(s, "valid")) for s in self.slots}
        novel = {s: bool(self.value(s, "novel")) for s in self.slots}
        differences = self.energy_differences(energies)
        stable = {s: s in differences and differences[s] <= self.energy_threshold for s in self.slots}
        vsun = vsun_p = 0
        for t in self.targets:
            groups = {int(j): g for j, g in unique.get(t, {}).get("groups", {}).items()}
            vsn = [j for j in range(self.k) if j in groups and valid[(t, j)] and stable[(t, j)] and novel[(t, j)]]
            vsun += len({groups[j] for j in vsn})
            vsun_p += len({groups[j] for j in vsn if pattern[(t, j)]})
        n = len(self.slots)
        at_1, at_k, per_slot, present = self.at_1, self.at_k, self.per_slot, self._present
        return dict(
            K=self.k,
            slots=n,
            present=per_slot(present("present")),
            lat_ok_1=at_1(present("lat_ok")),
            lat_ok_K=at_k(present("lat_ok")),
            match5_1=at_1(present("match_5")),
            match5_K=at_k(present("match_5")),
            match10_1=at_1(present("match_10")),
            match10_K=at_k(present("match_10")),
            vol_err_1_median=self._summary(np.median, "vol_err"),
            edge_err_1_mean=self._summary(np.mean, "edge_err"),
            angle_err_1_mean=self._summary(np.mean, "angle_err"),
            P=per_slot(pattern.get),
            P_1=at_1(pattern.get),
            P_K=at_k(pattern.get),
            topo=per_slot(present("topo_exact")),
            topo_1=at_1(present("topo_exact")),
            topo_K=at_k(present("topo_exact")),
            sm05_1=at_1(self._exists("rms05")),
            sm05_K=at_k(self._exists("rms05")),
            sm09_1=at_1(self._exists("rms09")),
            sm09_K=at_k(self._exists("rms09")),
            rms05_best_mean=self._best_rms_mean(),
            V=per_slot(valid.get),
            V_lenient=per_slot(present("valid_lenient")),
            S=per_slot(stable.get),
            U=float(np.mean([unique.get(t, {}).get("distinct", 0) / self.k for t in self.targets])),
            N=per_slot(novel.get),
            VSUN=vsun / n,
            VSUNP=vsun_p / n,
            any_V=at_k(valid.get),
            any_VSN=at_k(lambda s: valid[s] and stable[s] and novel[s]),
            any_VSNP=at_k(lambda s: valid[s] and stable[s] and novel[s] and pattern[s]),
            ligands_intact=per_slot(present("ligands_intact")),
            energy_done=len(energies),
            dE_median_meV=1000 * float(np.median(list(differences.values()))) if differences else None,
        )

    def _present(self, key: str) -> Callable[[Slot], object]:
        return lambda slot: self.value(slot, key)

    def _exists(self, key: str) -> Callable[[Slot], bool]:
        return lambda slot: self.value(slot, key) is not None

    def _summary(self, statistic: Callable, key: str) -> float | None:
        values = [self.value((t, self.best_slot(t)), key) for t in self.targets]
        values = [v for v in values if v is not None]
        return float(statistic(values)) if values else None

    def _best_rms_mean(self) -> float | None:
        """Mean over the targets with a structure match of the smallest RMS distance (site tolerance 0.5)."""
        best = []
        for t in self.targets:
            distances = [self.value((t, j), "rms05") for j in range(self.k)]
            distances = [d for d in distances if d is not None]
            if distances:
                best.append(min(distances))
        return float(np.mean(best)) if best else None
