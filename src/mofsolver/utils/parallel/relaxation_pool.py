# relaxation_pool.py
"""Restrained relaxation of many structures by several processes of the MACE environment on one GPU. A failed item
(the GPU memory of concurrent processes, a TorchScript kernel failure; a relaxation itself always returns a geometry)
is retried with two processes, then serially."""

import json
import os
import subprocess
from pathlib import Path

from mofsolver import paths

RETRY_PROCESSES = (2, 1)


def same_input(first: dict, second: dict) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


class RelaxationPool:
    def __init__(self, workdir: str | Path, tag: str, processes: int = 4) -> None:
        self.workdir, self.tag, self.processes = Path(workdir), tag, processes
        self.workdir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def environment(processes: int) -> dict:
        """CPU threads per process = cores / processes (the default threading oversubscribes the CPU with several
        processes; runtime only, results unchanged); less fragmentation of the shared GPU memory."""
        threads = str(max(1, (os.cpu_count() or 8) // max(1, processes)))
        environment = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        return environment | {"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}

    @staticmethod
    def previous(directory: str | Path, tag: str = "mace") -> dict:
        """{id: (input item, result)} of an earlier run directory (its <tag>_in*.json and <tag>_out*.json)."""
        directory, inputs, results = Path(directory), {}, {}
        for path in sorted(directory.glob(f"{tag}_in*.json")):
            inputs.update({item["id"]: item for item in json.loads(path.read_text())})
        for path in sorted(directory.glob(f"{tag}_out*.json")):
            results.update({r["id"]: r for r in json.loads(path.read_text()) if "error" not in r})
        return {key: (inputs[key], results[key]) for key in results if key in inputs}

    def launch(self, items: list[dict], processes: int, name: str) -> dict:
        """Relaxes items[k::processes] in process k (inputs and outputs <tag>_<name>in<k>.json); -> results by id."""
        running = []
        for k in range(processes):
            chunk = items[k::processes]
            if not chunk:
                continue
            source, target = (
                self.workdir / f"{self.tag}_{name}in{k}.json",
                self.workdir / f"{self.tag}_{name}out{k}.json",
            )
            source.write_text(json.dumps(chunk))
            command = [paths.MACE_PYTHON, "-m", "mofsolver.cli.predict.structure.restrained", str(source), str(target)]
            process = subprocess.Popen(
                command, env=self.environment(processes), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            running.append((process, target))
        results = {}
        for process, target in running:
            process.wait()
            if target.exists():
                results.update({r["id"]: r for r in json.loads(target.read_text())})
        return results

    def relax(self, items: list[dict], reuse: dict | None = None) -> dict:
        """Results by id; reuse: `previous` of an earlier run, whose items with an identical input are not relaxed
        again. Writes <tag>_out.json in the order of the items."""
        done = {}
        if reuse:
            done = {
                i["id"]: dict(reuse[i["id"]][1], reused=True)
                for i in items
                if i["id"] in reuse and same_input(i, reuse[i["id"]][0])
            }
        pending = [item for item in items if item["id"] not in done]
        results = self.launch(pending, self.processes, "")
        for processes in RETRY_PROCESSES:
            retry = [item for item in pending if item["id"] not in results or "error" in results[item["id"]]]
            if not retry:
                break
            for identifier, result in self.launch(retry, processes, f"retry{processes}_").items():
                results[identifier] = result | {"retried": True}
        results.update(done)
        ordered = [results[item["id"]] for item in items if item["id"] in results]
        (self.workdir / f"{self.tag}_out.json").write_text(json.dumps(ordered))
        return results
