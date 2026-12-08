# __init__.py
"""Unit-cell candidates: reflection lists, edits, re-labellings, pool rows and the selection.

    edit          Proposals around the cells fitted to the Reflection Transformer's lists, refined and scored
    pool_rows     Refine and score the Reflection Transformer's lists (--baseline), or the proposals of a diffusion ...
    relabel       Indexing MDLM as a re-labeller of the Reflection Transformer's lists
    select_cells  Cells selected by the figure of merit for the targets of a panel (and the next ones, as a ...
    write_lists   Reflection lists of a split: the greedy list and k samples (temperature 0.8) of every pattern
"""
