# __init__.py
"""Restrained relaxation with uMOF-MH and refinement against the pattern.

    connectivity_restraint    Two-sided harmonic restraint of the restrained relaxation, an ASE calculator
    energy_runs               Stability runs of a method on the GPU (inputs, shards in the mace-torch environment ...
    pattern_refinement        Refinement of one candidate against the pattern
    pattern_refinement_items  Inputs of the refinement against the pattern
    pattern_refinement_runs   The files of a refinement against the pattern (refinement_directory/<row>__<tag>.*)
    pattern_term              ASE calculator of the pattern term of the refinement against the pattern
    relaxed_energy            Energies with uMOF-MH (head r2scan+d4)
    restrained_relaxation     Restrained relaxation: uMOF-MH in the fixed cell with FIRE plus the connectivity ...
"""
