# reflection_tokens.py
"""The reflection list as tokens (thesis, Section 'Reflection Transformer'): one record of six columns per reflection,
h, k, l as classes of -24..24 (the h column also carries STOP), the coarse and the fine 2theta bin, and the intensity
level. A record is five sequence positions: the two 2theta columns are read and predicted at one position."""

import numpy as np
import torch

from .reflection_bins import COARSE_BINS, FINE_BINS, INTENSITY_LEVELS, intensity_of_level, two_theta_of_coarse_and_fine

MAX_REFLECTIONS = 128  # per list; p99 of the observable reflections is 105
MIN_INDEX, MAX_INDEX = -24, 24
INDEX_CLASSES = MAX_INDEX - MIN_INDEX + 1  # 49
STOP = INDEX_CLASSES  # extra class of the h column: no more reflections
FIELDS = ("h", "k", "l", "tt", "i")
FIELD_COLUMNS = ((0,), (1,), (2,), (3, 4), (5,))
COLUMN_CLASSES = (
    (INDEX_CLASSES + 1,),
    (INDEX_CLASSES,),
    (INDEX_CLASSES,),
    (COARSE_BINS, FINE_BINS),
    (INTENSITY_LEVELS,),
)
COLUMNS = 6


def index_class(hkl: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if isinstance(hkl, torch.Tensor):
        return hkl.long().clamp(MIN_INDEX, MAX_INDEX) - MIN_INDEX
    return np.clip(np.asarray(hkl, dtype=np.int64), MIN_INDEX, MAX_INDEX) - MIN_INDEX


def decode(tokens: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first `count` records [R, 6] -> (hkl [n, 3], 2theta [n], I [n])."""
    records = np.asarray(tokens)[:count]
    assert records.shape[1:] == (COLUMNS,)
    hkl = records[:, :3].astype(np.int64) + MIN_INDEX
    return hkl, two_theta_of_coarse_and_fine(records[:, 3], records[:, 4]), intensity_of_level(records[:, 5])
