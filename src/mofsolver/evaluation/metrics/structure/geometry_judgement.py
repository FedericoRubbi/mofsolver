# geometry_judgement.py
"""Thresholds applied to the geometric measurements (thesis, Table 'Checks of the validity criterion')."""

CHECKS = ("cell", "bonds_realised", "bond_lengths", "coordination", "ligand_angles", "clashes", "fragments")


def judge(measurements: dict, thresholds: dict) -> dict:
    """Per-check booleans and 'valid' (all checks)."""
    if measurements.get("degenerate"):
        return dict(dict.fromkeys(CHECKS, False), valid=False)
    m, t = measurements, thresholds
    checks = {
        "cell": t["density"][0] <= m["density"] <= t["density"][1],
        "bonds_realised": m["pair_recall"] >= t["realised_min"] and m["pair_precision"] >= t["realised_min"],
        "bond_lengths": m["bonds_beyond_cutoff"] == 0
        and all(
            t["bond_ratio"][name][0] <= low and high <= t["bond_ratio"][name][1]
            for name, (low, high) in m["bond_ratio"].items()
        ),
        "coordination": m["cn_mismatch_metals"] == 0
        and (m["min_metal_angle"] is None or m["min_metal_angle"] >= t["min_metal_angle"]),
        "ligand_angles": m["min_ligand_angle"] is None or m["min_ligand_angle"] >= t["min_ligand_angle"],
        "clashes": m["min_nonbonded_ratio"] is None or m["min_nonbonded_ratio"] >= t["min_nonbonded_ratio"],
        "fragments": m["fragments_realised"] == m["fragments_supplied"],
    }
    checks["valid"] = all(checks.values())
    return checks
