# __init__.py
"""Lattice mathematics without learning: crystal systems, point groups, reduction and settings.

    canonical_setting   Labels of the reflections in the Niggli-reduced primitive setting of their cell
    crystal_systems     Constraints of the crystal systems on p = (G*11, G*22, G*33, 2 G*12, 2 G*13, 2 G*23)
    holohedry           Point group of a lattice and canonical Miller indices under it
    indexing/           Refinement of candidate cells against peaks, figure of merit, candidate pool and selection
    line_list           Allowed lines of a cell: integer h, one of each Friedel pair, with 0 < Q(h) <= Q_max ...
    metric_fit          Weighted least-squares fit of the six entries of G* to indexed peaks, Q_obs = h^T G* h
    niggli_reduction    Niggli reduction of a metric with pymatgen, as an integer change of basis
    reference_lattices  Centring index and primitive lattice of a stored reference structure (spglib, symprec 0.1) ...
    reflection_lattice  Integer basis of the lattice spanned by the Miller indices of the observed reflections
    setting_search      Integer change of basis between two lattices from their metrics alone
"""
