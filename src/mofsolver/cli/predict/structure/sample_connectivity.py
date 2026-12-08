# sample_connectivity.py
"""Joint mode: one connectivity (and placement) per instance of a panel; '<id>|A' block adjacency, '<id>|C' channels,
'<id>|X' points, and the exact-match rates in <out>.json. --model sequential samples the model of the ablation.

    python -m mofsolver.cli.predict.structure.sample_connectivity --model joint --checkpoint <weights> \\
        --panel bench_hmof_test \
        --cell pred --seed 0 --out gen.npz
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mofsolver import paths
from mofsolver.models.linker_encoder.linker_embeddings import LinkerEmbeddings
from mofsolver.models.topology.checkpoint import TopologyCheckpoint
from mofsolver.models.topology.data.panel_rows import panel_rows, registry_lookups
from mofsolver.models.topology.sampling.panel_connectivity import MODELS, PanelConnectivity


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--panel", default="dev")
    parser.add_argument("--cell", choices=["true", "pred"], default="true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ligand-cache", default=str(paths.cache() / "ligand_cache.npz"))
    parser.add_argument("--weights", choices=["ema", "model"], default="ema")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    arguments = parse()
    device = torch.device(arguments.device)
    rows, missing, entries = panel_rows(arguments.panel, arguments.cell, arguments.limit)
    _, relations = registry_lookups()
    embeddings = LinkerEmbeddings(arguments.ligand_cache, device=arguments.device)
    model, checkpoint, schedule = TopologyCheckpoint.load(
        arguments.checkpoint, arguments.model, arguments.weights, device
    )
    sampler = PanelConnectivity(arguments.model, model, checkpoint, schedule, embeddings, relations, device)
    rows.sort(key=lambda r: len(r["pts"]))
    generator = torch.Generator(device=arguments.device).manual_seed(arguments.seed)
    out, answers, started = {}, [], time.time()
    for start in range(0, len(rows), arguments.batch_size):
        chunk = rows[start : start + arguments.batch_size]
        arrays, chunk_answers = sampler.sample(chunk, generator)
        out |= arrays
        answers += chunk_answers
        print(f"{start + len(chunk)}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arguments.out, **out)

    def rate(key: str) -> float | None:
        return round(float(np.mean([bool(r[key]) for r in answers])), 4) if answers else None

    summary = {key: getattr(arguments, key) for key in ("model", "checkpoint", "panel", "cell", "seed")}
    summary |= {
        "n": len(entries),
        "generated": len(answers),
        "missing": missing,
        "exact_block": rate("exact_block"),
        "exact_atomic": rate("exact_atomic"),
    }
    summary |= {"wildcard": int(sum(r["wildcard"] for r in answers)), "seconds": round(time.time() - started, 1)}
    Path(arguments.out.replace(".npz", ".json")).write_text(
        json.dumps({"summary": summary, "rows": answers}, indent=1) + "\n"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
