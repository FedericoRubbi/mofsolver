# audit.py
"""Summary of a cache of coarse rows: sizes, metal-block pairs and edges, channel variables, wildcard contacts."""

import collections

import numpy as np

from mofsolver.core.representation.coarse.roles import ROLE_BLOCK, ROLE_METAL


def distribution(values: list | np.ndarray, kind: type = float) -> dict | None:
    if not len(values):
        return None
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)), "max": kind(np.max(values))}


def cache_audit(rows: list[dict], excluded: collections.Counter, split: str, max_atoms: int, bond_version: str) -> dict:
    pairs = sum(int(r["mb_mask"].sum() // 2) for r in rows)
    edges = sum(int((r["adjacency"] & r["mb_mask"]).sum() // 2) for r in rows)
    variables = sum(int(sum(r["block_K"][r["role"] == ROLE_BLOCK]) * (r["role"] == ROLE_METAL).sum()) for r in rows)
    positives = sum(len(r["chan_pos"]) for r in rows)
    channel_counts = np.concatenate([r["block_K"][r["role"] == ROLE_BLOCK] for r in rows]) if rows else np.zeros(0)
    bonds_per_edge = collections.Counter()
    for r in rows:
        bonds_per_edge.update(collections.Counter((int(m), int(b)) for m, b, _ in r["chan_pos"]).values())
    total = sum(bonds_per_edge.values()) or 1
    counts = None
    if len(channel_counts):
        counts = {
            "mean": float(channel_counts.mean()),
            "p90": float(np.percentile(channel_counts, 90)),
            "max": int(channel_counts.max()),
        }
    nodes = distribution([len(r["z"]) for r in rows], int)
    return {
        "split": split,
        "bond_version": bond_version,
        "accepted": len(rows),
        "excluded": dict(excluded),
        "max_atoms": max_atoms,
        "representation": "organic_block",
        "target": "organic_block_quotient_plus_donor_channels",
        "nodes": nodes,
        "metal_block_pairs": pairs,
        "metal_block_edges": edges,
        "channel_variables": variables,
        "channel_positives": positives,
        "channel_positive_weight": (variables - positives) / max(1, positives),
        "wildcard_pairs": sum(r["n_wildcard_pairs"] for r in rows),
        "wildcard_only_pairs": sum(r["n_wildcard_only"] for r in rows),
        "atomic_unreachable_structures": sum(r["atomic_unreachable"] for r in rows),
        "K_per_block": counts,
        "atomic_bonds_per_metal_block_edge": {str(k): round(v / total, 4) for k, v in sorted(bonds_per_edge.items())},
    }
