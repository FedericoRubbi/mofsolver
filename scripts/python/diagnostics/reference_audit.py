# reference_audit.py
"""Audit of one deposited structure: periodic dimension and interpenetration of its quotient graph, multiplicities and
shift vectors of its decorations, wildcard contacts, and the largest shift in three gauges (ours, the record's,
barycentric)."""

from mofsolver.core.chemistry.linkers.dataset_registry import dataset_registry
from mofsolver.core.crystal.periodic.barycentric_embedding import BarycentricEmbedding
from mofsolver.core.crystal.periodic.quotient_graph import QuotientGraph
from mofsolver.core.representation.coarse.row import MODEL_BONDS
from mofsolver.core.representation.decoration.deposited_reference import DepositedReference
from mofsolver.utils.io.record_store import RecordStore


def audit_structure(task: tuple[str, int]) -> dict:
    split, index = task
    record = RecordStore(split).read(index)
    try:
        reference = DepositedReference.of(record, split, index, dataset_registry())
    except Exception as error:  # noqa: BLE001  (every failure excludes the structure, counted by reason)
        return {"idx": index, "excluded": str(error)[:60]}
    decorations, count = reference.decorations, len(reference.atomic_numbers)
    graph = QuotientGraph(count, reference.edges)
    barycentric, _ = BarycentricEmbedding(graph).wrapping_gauge()
    record_edges = QuotientGraph.canonical_edges(MODEL_BONDS.bonds(record))
    components = graph.periodic_components()
    return {
        "idx": index,
        "filename": record["filename"],
        "refcode": record.get("refcode"),
        "v3_origin": record.get("v3_origin"),
        "v2_filenames": record.get("v2_filenames") or [],
        "n_atoms": count,
        "n_coarse": len(reference.row["z"]),
        "ordinary": [list(map(list, shifts)) for shifts in decorations.ordinary.values()],
        "attach": [list(map(list, shifts)) for shifts in decorations.attach.values()],
        "n_wildcard": len(decorations.wildcard),
        "wildcard_multi": sum(len(shifts) > 1 for shifts in decorations.wildcard.values()),
        "max_shift_ours": graph.max_abs_shift(),
        "max_shift_raw": QuotientGraph(count, record_edges).max_abs_shift(),
        "max_shift_bary": QuotientGraph(count, barycentric.edges).max_abs_shift(),
        "main_rank": components[0].rank,
        "main_index": components[0].index,
        "n_comp": len(components),
        "comp_ranks": [component.rank for component in components],
    }
