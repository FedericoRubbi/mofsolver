# audit_references.py
"""Audit of the deposited structures of a split: dimension, interpenetration, multiplicity of the bonds, shift vectors,
wildcard contacts.

    python scripts/python/diagnostics/audit_references.py --split val --workers 12 --out audit_val.json
"""

import argparse
import collections
import json
import time
from multiprocessing import Pool
from pathlib import Path

from reference_audit import audit_structure

from mofsolver.utils.io.record_store import RecordStore


def histogram(rows: list[dict], key: str) -> dict:
    return dict(sorted(collections.Counter(row[key] for row in rows).items(), key=lambda item: str(item[0])))


def shift_statistics(rows: list[dict]) -> dict:
    """Multiplicities and shift vectors of the attachments and ordinary bonds."""
    vectors, multiplicity, components = collections.Counter(), collections.Counter(), collections.Counter()
    by_kind = {
        kind: (collections.Counter(), collections.Counter()) for kind in ("attach", "ordinary")
    }  # vectors, multiplicity
    large, relations = 0, 0
    for row in rows:
        for kind in ("attach", "ordinary"):
            for shifts in row[kind]:
                relations += 1
                multiplicity[len(shifts)] += 1
                by_kind[kind][1][len(shifts)] += 1
                for shift in shifts:
                    vectors[tuple(shift)] += 1
                    by_kind[kind][0][tuple(shift)] += 1
                    components.update(abs(v) for v in shift)
                large += any(max(abs(v) for v in shift) > 1 for shift in shifts)
    total = sum(vectors.values())
    largest = {shift: max(abs(v) for v in shift) for shift in vectors}
    within = {cube: sum(count for shift, count in vectors.items() if largest[shift] <= cube) for cube in (1, 2)}
    outside = [[list(shift), count] for shift, count in vectors.most_common() if max(abs(v) for v in shift) > 1][:40]
    return {
        "relations": relations,
        "shift_vectors": total,
        "distinct_vectors": len(vectors),
        "frac_vectors_in_cube1": within[1] / max(total, 1),
        "frac_vectors_in_cube2": within[2] / max(total, 1),
        "relations_with_abs_gt1": large,
        "component_abs_hist": dict(sorted(components.items())),
        "multiplicity_all": dict(sorted(multiplicity.items())),
        "multiplicity_attach": dict(sorted(by_kind["attach"][1].items())),
        "multiplicity_ordinary": dict(sorted(by_kind["ordinary"][1].items())),
        "top_vectors_attach": [[list(shift), count] for shift, count in by_kind["attach"][0].most_common(30)],
        "top_vectors_ordinary": [[list(shift), count] for shift, count in by_kind["ordinary"][0].most_common(15)],
        "vectors_outside_cube1": outside,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    indices = list(range(min(len(RecordStore(arguments.split)), arguments.limit or 10**9)))
    started = time.time()
    with Pool(arguments.workers) as pool:
        results = pool.map(audit_structure, [(arguments.split, i) for i in indices], chunksize=8)
    accepted = [row for row in results if "excluded" not in row]
    excluded = collections.Counter(row["excluded"] for row in results if "excluded" in row)
    out = {"split": arguments.split, "records": len(indices), "accepted": len(accepted), "excluded": dict(excluded)}
    out["seconds"] = round(time.time() - started, 1)
    out |= shift_statistics(accepted)
    out |= {
        "structures_with_wildcard": sum(row["n_wildcard"] > 0 for row in accepted),
        "wildcard_attachments": sum(row["n_wildcard"] for row in accepted),
    }
    out |= {
        key: histogram(accepted, key)
        for key in ("max_shift_ours", "max_shift_raw", "max_shift_bary", "main_rank", "main_index")
    }
    out["n_components"] = dict(sorted(collections.Counter(min(row["n_comp"], 10) for row in accepted).items()))
    out["structures_with_lower_dim_components"] = sum(any(rank < 3 for rank in row["comp_ranks"]) for row in accepted)
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.out).write_text(json.dumps(out, indent=1, default=str))
    Path(arguments.out.replace(".json", "_per_structure.json")).write_text(json.dumps(accepted, default=str))
    hidden = ("top_vectors_attach", "top_vectors_ordinary", "vectors_outside_cube1")
    print(json.dumps({k: v for k, v in out.items() if k not in hidden}, indent=1, default=str))


if __name__ == "__main__":
    main()
