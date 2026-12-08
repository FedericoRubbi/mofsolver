# __init__.py
"""Structure criteria: validity, structure match, uniqueness, novelty, pattern agreement.

    geometry_judgement    Thresholds applied to the geometric measurements
    geometry_measurement  Geometric measurements of a structure against a supplied bond graph
    novelty_index         Training structures of at most 256 atoms grouped by reduced formula, the reference set of ...
    pattern_agreement     Agreement of a structure with a stored pattern
    structure_match       Structure match with pymatgen's StructureMatcher
    target_selection      Whether an hMOF-100 test structure can be a benchmark target
    uniqueness            Uniqueness: the candidates of one target grouped by StructureMatcher at its default ...
    validity              Validity of a candidate
"""
