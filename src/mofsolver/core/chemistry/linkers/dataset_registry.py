# dataset_registry.py
"""The linker types of the dataset, merged over its splits."""

from functools import lru_cache

from mofsolver import paths
from mofsolver.paths import SPLITS

from .linker_registry import LinkerRegistry


@lru_cache(maxsize=1)
def dataset_registry(splits: tuple[str, ...] = SPLITS) -> LinkerRegistry:
    return LinkerRegistry.load_merged(paths.cache() / f"registry_{split}.json" for split in splits)
