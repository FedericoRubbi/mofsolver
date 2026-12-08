# atomic_save.py
"""torch.save to a temporary file first, so that an interrupted save leaves the previous file intact."""

import os
from pathlib import Path

import torch


def save_atomically(value: object, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)
