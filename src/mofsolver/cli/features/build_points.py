# build_points.py
"""Points of every coarse row of a split (DonorPoints), written as cache/joint_<split>.npy with an audit.

python -m mofsolver.cli.features.build_points --split train
"""

import argparse
import collections
import json
from multiprocessing import Pool

import numpy as np

from mofsolver import paths
from mofsolver.core.representation.coarse.donor_points import DonorPoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    rows = np.load(paths.cache() / f"{arguments.split}.npy", allow_pickle=True).tolist()
    for row in rows:
        row.pop("block_xyz", None)
    with Pool(arguments.workers, initializer=DonorPoints.start) as pool:
        results = {
            identity: (points, reason) for identity, points, reason in pool.imap(DonorPoints.of, rows, chunksize=16)
        }
    out, dropped = [], collections.Counter()
    for row in rows:
        points, reason = results[row["sample_id"]]
        if points is None:
            dropped[reason] += 1
        else:
            out.append(dict(row, **points))
    np.save(paths.cache() / f"joint_{arguments.split}.npy", np.asarray(out, dtype=object), allow_pickle=True)
    donors, nodes = np.array([len(r["sub_block"]) for r in out]), np.array([len(r["pts"]) for r in out])
    audit = {
        "split": arguments.split,
        "rows": len(rows),
        "kept": len(out),
        "dropped": dict(dropped),
        "n_sub_median": float(np.median(donors)),
    }
    audit |= {
        "nodes_median": float(np.median(nodes)),
        "nodes_p90": float(np.percentile(nodes, 90)),
        "nodes_max": int(nodes.max()),
    }
    audit["mean_n2"] = float((nodes.astype(float) ** 2).mean())
    (paths.cache() / f"joint_{arguments.split}.audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
