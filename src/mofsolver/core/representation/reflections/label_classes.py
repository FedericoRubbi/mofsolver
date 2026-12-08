# label_classes.py
"""Classes of the Miller-index labels: h + 24 for h in -24..24, NONE for a peak that is not a reflection of the lattice,
MASK as input only; IGNORE marks the labels of the dead peaks of a batch."""

from .reflection_tokens import MAX_INDEX

NONE = 2 * MAX_INDEX + 1  # 49
LABEL_CLASSES = NONE + 1  # 50 output classes per index
MASK = LABEL_CLASSES  # 50
IGNORE = -100
