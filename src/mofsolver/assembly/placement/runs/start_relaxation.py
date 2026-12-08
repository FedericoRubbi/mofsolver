# start_relaxation.py
"""The third phase of cli.predict.structure.place: restrained relaxation of the TOP starts of lowest objective of every
structure, and the evaluation of both stages of every relaxation."""

import collections
import json
import time
from multiprocessing import Pool
from pathlib import Path

from mofsolver.assembly.placement.placed_structure import PlacedStructure
from mofsolver.assembly.placement.relaxation_input import relaxation_item
from mofsolver.utils.parallel.relaxation_pool import RelaxationPool

from .start_evaluation import evaluate

STAGES = ("restrained", "free")


def relax_starts(
    placed: list[PlacedStructure], records: dict, top: int, reuse: str | None, processes: int, workers: int, out: Path
) -> tuple:
    """(relaxation results by 'id|start', evaluations by id -> stage -> start, seconds); writes measurements.json. The
    `top` starts of lowest objective of every structure are relaxed in `processes` MACE processes; `reuse` is an earlier
    run whose identical inputs are reused."""
    chosen = [(structure, start) for structure in placed for start in records[structure.identifier]["order"][:top]]
    items = [
        relaxation_item(
            f"{structure.identifier}|{start}",
            structure.instance.reference.atomic_numbers,
            structure.lattice,
            structure.starts[start],
            structure.problem.all_pairs,
        )
        for structure, start in chosen
    ]
    started = time.time()
    previous = RelaxationPool.previous(reuse) if reuse else None
    relaxed = RelaxationPool(out, "mace", processes).relax(items, previous)
    seconds, tasks, keys = time.time() - started, [], []
    for structure, start in chosen:
        result = relaxed[f"{structure.identifier}|{start}"]
        for stage in (stage for stage in STAGES if stage in result):
            geometry = (result[stage]["lattice"], result[stage]["frac"])
            instance = structure.instance
            tasks.append(
                (instance.reference.atomic_numbers, *geometry, structure.problem.all_pairs, instance.ligand_of)
            )
            keys.append((structure.identifier, start, stage))
    with Pool(workers) as pool:
        evaluations = pool.map(evaluate, tasks, chunksize=2)
    after, measurements = collections.defaultdict(lambda: collections.defaultdict(dict)), {}
    for (identifier, start, stage), result in zip(keys, evaluations, strict=True):
        measurements[f"{identifier}|{start}|{stage}"] = result.pop("m")
        after[identifier][stage][start] = result
    (out / "measurements.json").write_text(json.dumps(measurements, default=float))
    return relaxed, after, seconds
