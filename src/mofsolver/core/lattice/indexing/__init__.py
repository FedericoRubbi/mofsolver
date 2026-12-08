# __init__.py
"""Refinement of candidate cells against peaks, figure of merit, candidate pool and selection.

    candidate_pool        The 447 refined candidate cells per pattern and the selection by figure of merit
    candidate_refinement  Refinement of a candidate cell as the lattice stage applies it
    cell_selection        The cells of a pattern ranked by figure of merit, de-duplicated, with the conventional ...
    figure_of_merit       de Wolff's figure of merit of an indexing
    hard_refinement       Hard refinement of a candidate cell against the observed peaks
    list_cell_fit         The cell of an indexed reflection list
    refined_cell          Result of refining a candidate cell against the observed peaks
    soft_refinement       Soft refinement of a candidate cell: every peak is attracted to all lines
"""
