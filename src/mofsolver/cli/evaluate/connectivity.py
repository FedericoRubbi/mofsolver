# connectivity.py
"""Certificate of the coarse bond graph of every candidate and its novelty against the training structures of the same
formula (thesis, Section 'Uniqueness and Novelty', connectivity equivalence).

    python -m mofsolver.cli.evaluate.connectivity <dataset> test <method> <stage> [--workers 12]
    -> results/scores/<dataset>_test/<method>__<stage>.topo.jsonl   (needs the scores of the same file)
"""

import argparse
import json
from pathlib import Path

from mofsolver.evaluation.metrics.connectivity.certificates import Certificates


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "panel", "method", "stage"):
        parser.add_argument(name)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    certificates = Certificates(args.dataset, args.panel, args.method, args.stage)
    results, computed = certificates.results(args.workers)
    out = certificates.files.path("topo")
    with open(out, "w") as handle:
        handle.writelines(json.dumps(result) + "\n" for result in results)
    with_graph, novel = sum(r["cert"] is not None for r in results), sum(r["novel_topo"] for r in results)
    print(
        f"{args.dataset} {args.method} {args.stage}: {len(results)} slots, {with_graph} with a coarse graph, {novel} "
        f"topologically novel, {computed} new train certs -> {Path(out).name}"
    )


if __name__ == "__main__":
    main()
