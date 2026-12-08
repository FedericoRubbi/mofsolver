# __init__.py
"""Reflections, powder patterns and profiles, and the Bragg geometry of peak positions.

    bragg_geometry      Positions of reflections: Q = |g|^2 = (2 sin(theta) / lambda)^2 and the quadratic form Q(h) ...
    powder_pattern      Powder pattern of a structure in a fixed cell, differentiable in the positions (thesis, app
    profile_rendering   Profiles rendered from reflections on the device
    profile_similarity  Normalisation and comparison of powder profiles
    record_reflections  Reflections of a record with their Miller indices (pymatgen, Cu Ka, 3-30 degrees)
    reflections         Reflections of a cell inside a 2-theta window, selected as in pymatgen's XRDCalculator
"""
