# __init__.py
"""Training of the Reflection Transformer.

    cell_perturbation   Consistent perturbation of a training pair
    reflection_targets  Target lists of training pairs: the observable reflections of every structure as token records
    sequence_loss       Teacher-forced cross entropy over every field of the reflection stream, plus the STOP decision
    teacher_forced      Teacher-forced loss and per-column accuracy of a split (clean profiles and the structures' ...
    trainer             Training loop of the Reflection Transformer
    training_pair       A consistent training pair: with magnitude m > 0 the cell is perturbed, the reflections ...
"""
