# context_fit.py
"""The serialised CIFs of deCIFer restricted to those within its context (3,074 tokens)."""

import os

import h5py
import numpy as np

MAX_TOKENS = 3074


def fitting(source: str, destination: str) -> dict:
    """Copies every dataset of the HDF5 file restricted to the CIFs within MAX_TOKENS; -> the counts."""
    with h5py.File(source, "r") as reading:
        keep = np.array([len(tokens) <= MAX_TOKENS for tokens in reading["cif_tokens"]])  # [C]
        kept = np.flatnonzero(keep)
        with h5py.File(destination + ".tmp", "w") as writing:
            for name in reading:
                writing.create_dataset(name, data=reading[name][...][kept], dtype=reading[name].dtype)
    if os.path.islink(destination) or os.path.exists(destination):
        os.remove(destination)
    os.rename(destination + ".tmp", destination)
    return {"total": int(len(keep)), "kept": int(keep.sum()), "dropped_over_context": int((~keep).sum())}
