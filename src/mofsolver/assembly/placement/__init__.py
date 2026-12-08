# __init__.py
"""Geometric refinement of rigid linkers on predicted points, and hydrogen regrowth.

    bond_windows          Distance windows of the geometric refinement
    geometric_refinement  Geometric refinement: rigid linkers (centre and quaternion), free metals and explicit ...
    hydrogen_regrowth     Regrowth of the linker hydrogens on the placed core
    oracle_start          Starts of the geometric refinement at the reference placement plus noise (ablation)
    pair_floors           Pair lists of the geometric refinement
    placed_structure      A structure of a placement run after the geometric refinement
    placement_problem     Static description of one structure for the geometric refinement
    pose_fit              Points -> rigid poses: the donors are unwrapped around the centroid of their block, every ...
    refinement_objective  Objective of the geometric refinement for S starts at once
    relaxation_input      Input records of the restrained relaxation from a placed structure and its supplied bonds
    runs/                 The phases of a placement run over a panel
"""
