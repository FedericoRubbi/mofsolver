# __init__.py
"""Reflection lists as tokens, bins and canonical labels.

    canonical_index    Canonical labels of the observable reflections
    fitted_list        A decoded Reflection Transformer list as the editors read it, with the cell fitted to it
    index_table        The canonical labels of one split as stored arrays (idx/<dataset>_<split>.npz)
    label_classes      Classes of the Miller-index labels
    reflection_bins    Quantisation of reflection lists as the Reflection Transformer emits them
    reflection_lists   Lists written by the Reflection Transformer (write_lists)
    reflection_tokens  The reflection list as tokens: one record of six columns per reflection, h, k, l as classes ...
"""
