# __init__.py
"""Crystal structures, cell parameters and metrics.

    bonds/            Bond perception rules and the bond graphs built from them
    cell_metric       Cell parameters and metric tensors G = L L^T (and G* = G^-1), checked for physical plausibility
    cell_parameters   Cell parameters (a, b, c, alpha, beta, gamma) in A and degrees, from a lattice matrix or from ...
    fragments/        Bonded fragments of a structure: ligands and organic/inorganic components
    periodic/         Periodic graphs: edges, adjacency, quotient graphs and their embedding
    structure         Crystal structure in fractional coordinates, as stored in the dataset records
"""
