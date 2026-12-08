# roles.py
"""Roles of the nodes of a coarse structure and the classes of the candidate-donor relations."""

ROLE_METAL, ROLE_INORGANIC, ROLE_BLOCK, ROLE_DONOR = 0, 1, 2, 3  # donor points exist in Topology MiDi only
RELATION_CLASSES, RELATION_PAD = 10, 9  # DonorCandidates.relations classes 0..8, 9 = padding
