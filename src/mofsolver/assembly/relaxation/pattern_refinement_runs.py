# pattern_refinement_runs.py
"""The files of a refinement against the pattern (refinement_directory/<row>__<tag>.*): its shards, run in processes
of the MACE environment (then the failed items in one process), and the merge of their results into a candidate
file."""

import contextlib
import json
import subprocess
from pathlib import Path

import numpy as np

from mofsolver import paths
from mofsolver.utils.io.candidate_file import CandidateFile
from mofsolver.utils.io.json_lines import read_json_lines

from .pattern_refinement_items import refinement_directory

REPORTED = ("rwp_start", "rwp_end", "steps", "passthrough", "error")
WORKER = "mofsolver.cli.predict.structure.pattern_refinement_worker"


class PatternRefinementRuns:
    def __init__(self, dataset: str, panel: str, row: str, tag: str) -> None:
        self.dataset, self.panel, self.row, self.tag = dataset, panel, row, tag
        self.directory, self.prefix = refinement_directory(dataset, panel), f"{row}__{tag}"

    def shard_files(self, shard: str) -> tuple[int, int, Path, Path]:
        """(index, count, items, results) of shard 'i/n', or of 'retry': the items of the first pass that failed."""
        if shard == "retry":
            return (
                0,
                1,
                self.directory / f"{self.prefix}.retry_in.jsonl",
                self.directory / f"{self.prefix}.s_retry.jsonl",
            )
        index, count = map(int, shard.split("/"))
        return (
            index,
            count,
            self.directory / f"{self.prefix}.in.jsonl",
            self.directory / f"{self.prefix}.s{index}.jsonl",
        )

    def worker_command(self, lam: float, steps: int, shard: str) -> list[str]:
        options = ["--lam", str(lam), "--steps", str(steps), "--tag", self.tag, "--shard", shard]
        return [paths.MACE_PYTHON, "-m", WORKER, self.dataset, self.panel, self.row, *options]

    def run(self, shards: int, lam: float, steps: int) -> tuple[list[int], int, int | None]:
        """(exit codes of the shards, number of failed items, exit code of their retry or None)."""
        with contextlib.ExitStack() as stack:
            processes = []
            for i in range(shards):
                log = stack.enter_context(open(self.directory / f"{self.prefix}.s{i}.log", "a"))
                command = self.worker_command(lam, steps, f"{i}/{shards}")
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            codes = [process.wait() for process in processes]
        results = [r for path in self.directory.glob(f"{self.prefix}.s[0-9]*.jsonl") for r in read_json_lines(path)]
        failed = {r["key"] for r in results if r.get("error")}
        if not failed:
            return codes, 0, None
        with open(self.directory / f"{self.prefix}.retry_in.jsonl", "w") as handle:  # merge lets s_retry override
            lines = (self.directory / f"{self.prefix}.in.jsonl").read_text().splitlines(keepends=True)
            handle.writelines(line for line in lines if json.loads(line)["key"] in failed)
        with open(self.directory / f"{self.prefix}.s_retry.log", "a") as log:
            code = subprocess.call(self.worker_command(lam, steps, "retry"), stdout=log, stderr=subprocess.STDOUT)
        return codes, len(failed), code

    def merge(self, source_stage: str) -> tuple[dict, object]:
        """(counts, written file) of the candidates of stage <tag>: the refined geometry of every slot with a result."""
        results = {}
        for path in sorted(self.directory.glob(f"{self.prefix}.s*.jsonl")):  # s0 .. s7, then s_retry overrides
            results.update({result["key"]: result for result in read_json_lines(path)})
        counts = {
            "refined": 0,
            "passthrough": 0,
            "missing": 0,
            "error": sum(1 for r in results.values() if r.get("error")),
        }
        items = []
        for candidate in CandidateFile(self.dataset, self.panel, self.row, source_stage).read():
            slot = {"target": candidate["target"], "k": candidate["k"]}
            result = results.get(f"{candidate['target']}:{candidate['k']}")
            if candidate.get("z") is None or result is None:
                counts["missing"] += candidate.get("z") is not None
                items.append(slot)
                continue
            counts["passthrough" if result.get("passthrough") else "refined"] += 1
            meta = dict(candidate.get("meta") or {}, refine={key: result[key] for key in REPORTED if key in result})
            geometry = {
                "z": np.asarray(candidate["z"]),
                "lat": np.asarray(candidate["lat"]),
                "frac": np.asarray(result["frac"]),
            }
            items.append(slot | geometry | {"meta": meta})
        return counts, CandidateFile(self.dataset, self.panel, self.row, self.tag).write(items)
