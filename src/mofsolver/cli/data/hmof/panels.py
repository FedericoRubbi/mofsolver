# panels.py
"""hMOF-100: panels of the instances Topology MiDi can express (in the coarse representation, dimension 1-3, no
wildcard contact, conformers for every linker type): the 200 benchmark targets and two validation panels of 100.

    python -m mofsolver.cli.data.hmof.panels     -> cache/panel_{test,test_full,dev,tuning}.json
"""

import collections
import json

import numpy as np

from mofsolver import paths
from mofsolver.evaluation.benchmark.panel_eligibility import PanelEligibility

# stored with every panel (the definition of the release)
DEFINITION = (
    "hMOF-100: panels of instances Topology MiDi can express (in the coarse representation, dimension 1-3, no wildcard "
    "contact, conformers for\nevery linker type): the 200 benchmark targets and two validation panels of 100.\n"
)
VALIDATION_PANEL = 100


def write_panel(name: str, split: str, panel: list[dict], extra: dict) -> None:
    content = {"name": name, "split": split, "panel": panel, "definition": DEFINITION} | extra
    (paths.cache() / f"panel_{name}.json").write_text(json.dumps(content, indent=1) + "\n")


def main() -> None:
    test, full, eligible = PanelEligibility("test"), [], []
    for target in json.loads((paths.PANELS / "hmof_test.json").read_text())["idx"]:
        entry, reason = test.verdict(f"test:{target}")
        full.append(
            {"target": int(target), "sample_id": f"test:{target}", "eligible": entry is not None, "why": reason}
        )
        if entry:
            eligible.append(dict(entry, target=int(target)))
    reasons = dict(collections.Counter(row["why"] for row in full))
    write_panel("test", "test", eligible, {"eligibility": reasons})
    write_panel("test_full", "test", full, {"eligibility": reasons})
    print("test", len(eligible), "/", len(full), reasons)
    validation, pool, reasons = PanelEligibility("val"), [], collections.Counter()
    for sample_id in sorted(validation.rows, key=lambda s: int(s.split(":")[1])):
        entry, reason = validation.verdict(sample_id)
        reasons[reason] += 1
        if entry:
            pool.append(entry)
    pick = np.random.default_rng(0).permutation(len(pool))
    write_panel("dev", "val", [pool[i] for i in pick[:VALIDATION_PANEL]], {"eligibility": dict(reasons)})
    write_panel(
        "tuning",
        "val",
        [pool[i] for i in pick[VALIDATION_PANEL : 2 * VALIDATION_PANEL]],
        {"eligibility": dict(reasons)},
    )
    print("val pool", len(pool), dict(reasons))


if __name__ == "__main__":
    main()
