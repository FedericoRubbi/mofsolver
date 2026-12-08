# panel_cells.py
"""A panel entry in the cell selected by the lattice stage."""


def benchmark_entry(entry: dict, cells: dict) -> dict:
    """The panel entry with the benchmark index and the first selected cell (cell_pred, its figure of merit and
    whether the lattice is right), if the lattice stage selected one."""
    target = int(entry["sample_id"].split(":")[1])
    out = {key: value for key, value in dict(entry, bench_idx=target).items() if key not in ("cell_pred", "lattice")}
    selected = cells.get(str(target), {}).get("cells", [])
    if selected:
        best = selected[0]
        out |= {"cell_pred": [float(x) for x in best["cell"]], "cell_pred_raw": best["cell"], "cell_pred_k": 1}
        out |= {"fom": best["fom"], "lattice": "ok" if best["lat_ok"] else "wrong"}
    return out
