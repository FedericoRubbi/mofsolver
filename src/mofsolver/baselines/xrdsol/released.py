# released.py
"""The released XRDSol (third_party/xrdsol): its package and scripts on the path, and the functions of its Fair-MOF
preparation used here."""

import sys

from mofsolver import paths

SOURCE = f"{paths.HOME}/third_party/xrdsol/src"
sys.path[:0] = [p for p in (SOURCE, f"{SOURCE}/scripts") if p not in sys.path]
from prepare_fairmof import (  # noqa: E402
    CRYSTAL_SYSTEMS,
    TWO_THETA_MAX,
    TWO_THETA_MIN,
    lattice_params,
    render_profile,
    write_split,
)

__all__ = [
    "CRYSTAL_SYSTEMS",
    "SOURCE",
    "TWO_THETA_MAX",
    "TWO_THETA_MIN",
    "lattice_params",
    "render_profile",
    "write_split",
]
