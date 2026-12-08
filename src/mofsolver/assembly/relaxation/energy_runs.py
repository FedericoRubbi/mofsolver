# energy_runs.py
"""Stability runs of a method on the GPU (inputs, shards in the mace-torch environment, merge), and the relaxed
candidates of the compared methods, which are their end points."""

import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.benchmark_dataset import SPLIT_OF, BenchmarkDataset
from mofsolver.utils.io.candidate_file import CandidateFile
from mofsolver.utils.io.result_files import ResultFiles

CPU_THREADS = 22


class EnergyRuns:
    """Inputs, shards and outputs of results/energy/<dataset>_<panel>/<method>__<stage>.*; the shards run in the
    mace-torch environment (`mofsolver.cli.evaluate.energy_worker`)."""

    def __init__(self, dataset: str, panel: str, method: str | None = None, stage: str = "raw") -> None:
        self.dataset, self.panel, self.method, self.stage = dataset, panel, method, stage
        self.directory = paths.RESULTS / f"energy/{dataset}_{panel}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.name = f"{method}__{stage}"

    def shard_files(self) -> list[Path]:
        return sorted(self.directory.glob(f"{self.name}.s*.jsonl"))

    def prepare(self) -> tuple[int, int]:
        """Every slot with a candidate and without a result in an existing shard; (written, already done)."""
        done = {row["key"] for path in self.shard_files() for row in ResultFiles.read_lines(path)}
        written = 0
        with open(self.directory / f"{self.name}.in.jsonl", "w") as handle:
            for slot in CandidateFile(self.dataset, self.panel, self.method, self.stage).read():
                key = f"{slot['target']}:{slot['k']}"
                if slot["z"] is None or key in done:
                    continue
                handle.write(
                    json.dumps(
                        dict(key=key, z=slot["z"].tolist(), lat=slot["lat"].tolist(), frac=slot["frac"].tolist())
                    )
                    + "\n"
                )
                written += 1
        return written, len(done)

    def run(self, shards: int, gpu: int) -> list[int]:
        """Exit codes of the shards."""
        environment = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            OMP_NUM_THREADS=str(max(1, CPU_THREADS // shards)),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        inputs = str(self.directory / f"{self.name}.in.jsonl")
        with ExitStack() as stack:
            processes = []
            for i in range(shards):
                log = stack.enter_context(open(self.directory / f"{self.name}.s{i}.log", "a"))
                command = [
                    paths.MACE_PYTHON,
                    "-m",
                    "mofsolver.cli.evaluate.energy_worker",
                    inputs,
                    str(self.directory / f"{self.name}.s{i}.jsonl"),
                    "--dtype",
                    "float32",
                    "--shard",
                    f"{i}/{shards}",
                ]
                processes.append(subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT))
            return [process.wait() for process in processes]

    def merge(self) -> int:
        rows = {}
        for path in self.shard_files():
            for row in ResultFiles.read_lines(path):
                rows[row["key"]] = row
        with open(ResultFiles(self.dataset, self.panel, self.method, self.stage).path("energy"), "w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows.values())
        return len(rows)

    def write_relaxed(self) -> object:
        """Relaxed candidates from the raw ones and their relaxations; a slot that was not relaxed keeps its raw
        geometry."""
        energies = {row["key"]: row for row in ResultFiles(self.dataset, self.panel, self.method, "raw").rows("energy")}
        out = []
        for slot in CandidateFile(self.dataset, self.panel, self.method, "raw").read():
            result = energies.get(f"{slot['target']}:{slot['k']}", {})
            if slot["z"] is None or "frac_relax" not in result:
                out.append(dict(slot, meta=dict(slot.get("meta", {}), relaxed=False)))
                continue
            meta = dict(
                slot.get("meta", {}), relaxed=True, converged=result.get("converged"), steps=result.get("steps")
            )
            out.append(dict(slot, frac=np.asarray(result["frac_relax"]), meta=meta))
        return CandidateFile(self.dataset, self.panel, self.method, "relaxed").write(out)

    def write_references(self) -> object:
        """The deposited structures of the panel as the candidate file of the method 'reference'."""
        dataset, split = BenchmarkDataset(self.dataset), SPLIT_OF[self.panel]
        items = []
        for t in dataset.panel(self.panel):
            reference = dataset.reference(split, t)
            items.append(
                dict(target=t, k=0, z=reference.atomic_numbers, lat=reference.lattice, frac=reference.fractional)
            )
        return CandidateFile(self.dataset, self.panel, "reference", "raw").write(items)
