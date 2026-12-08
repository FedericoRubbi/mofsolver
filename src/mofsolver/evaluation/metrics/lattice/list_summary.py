# list_summary.py
"""Pooled rates of many list scores (ListCriteria.score), as the Reflection Transformer reports them."""

from collections.abc import Sequence


def summarise(scores: Sequence[dict]) -> dict:
    """Micro-averaged precision and recall over all reflections (%), and structure-level rates (%)."""

    def total(key: str) -> float:
        return float(sum(score[key] for score in scores))

    def percent(numerator: float, denominator: float) -> float:
        return 100.0 * numerator / denominator if denominator else 0.0

    predicted, true = total("n_pred"), total("n_true")
    return {
        "n": len(scores),
        "tt_prec": percent(total("tt_tp_pred"), predicted),
        "tt_rec": percent(total("tt_tp_true"), true),
        "exact_hkl_prec": percent(total("ex_tp_pred"), predicted),
        "exact_hkl_rec": percent(total("ex_tp_true"), true),
        "inv_hkl_prec": percent(total("inv_tp_pred"), predicted),
        "inv_hkl_rec": percent(total("inv_tp_true"), true),
        "lat_ok": percent(total("lat_ok"), len(scores)),
        "inv_match10": percent(total("inv_match10"), len(scores)),
        "fit_ok": percent(total("fit_ok"), len(scores)),
        "whole_list_inv": percent(sum(score["inv_tp_true"] == score["n_true"] for score in scores), len(scores)),
    }


def summarise_candidates(rows: Sequence[dict], mode: str) -> dict:
    """The first candidate, the one with the highest figure of merit, and the best one (an oracle) of every
    structure."""
    candidates = [row[mode] for row in rows if row[mode]]
    if not candidates:
        return {}
    k = len(candidates[0])
    out = {"k1": summarise([c[0] for c in candidates])}
    if k > 1:
        out[f"fom@{k}"] = summarise([max(c, key=lambda s: s["fom"]) for c in candidates])
        out[f"oracle@{k}"] = summarise([max(c, key=lambda s: (s["inv_tp_true"], s["lat_ok"])) for c in candidates])
    return out
