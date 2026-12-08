# __init__.py
"""Linker types: canonical identity, molecular graph, registry and candidate donor atoms.

    canonical_form      Canonical identity of a linker type
    dataset_registry    The linker types of the dataset, merged over its splits
    donor_candidates    Candidate donor atoms of a linker type, their automorphisms and their graph relations
    heavy_atom_mapping  Correspondence between the heavy atoms of an RDKit molecule and the canonical positions of ...
    linker_graph        Molecular graph of a linker type in canonical positions, with its heavy-atom skeleton
    linker_registry     Registry of linker types: identity -> type record, stored as JSON
"""
