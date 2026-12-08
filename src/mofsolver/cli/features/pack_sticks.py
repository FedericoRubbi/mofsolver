# pack_sticks.py
"""Sticks of several shards of a large set packed into one file without padding.

    python -m mofsolver.cli.features.pack_sticks <first.npz> <out.npz> [more.npz ...]
"""

import sys

import numpy as np

from mofsolver.models.reflection_transformer.data.pack_reflections import pack


def main() -> None:
    sources, destination = [sys.argv[1], *sys.argv[3:]], sys.argv[2]
    parts = (dict(np.load(path, allow_pickle=False)) for path in sources)
    np.savez(destination, **pack(parts))
    print("wrote", destination)


if __name__ == "__main__":
    main()
