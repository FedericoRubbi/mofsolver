# paths.py
"""Every location used by the package, from environment variables (all optional):

    MOFSOLVER_HOME     repository checkout              default: the checkout this file belongs to
    MOFSOLVER_DATA     datasets, caches, weights        default: $MOFSOLVER_HOME/data
    MOFSOLVER_DATASET  hmof | fairmof                   default: hmof
    MOFSOLVER_RESULTS  stored scores and tables         default: $MOFSOLVER_HOME/results
    MOFSOLVER_WEIGHTS  released weights                 default: $MOFSOLVER_DATA/weights
    MOFSOLVER_MACE_PYTHON  interpreter of the environment with mace-torch (environments/mace.yml)

Layout of a dataset directory ($MOFSOLVER_DATA/<dataset>):
    records/{train,val,test}.lmdb   structures and patterns (key = 4-byte big-endian index, value = gzip(pickle(dict)))
    cache/                          everything derived from the records (linker types, conformers, coarse rows, points)
    lattice/                        everything the lattice stage derives from them
    runs/                           training and sampling outputs
The functions read DATA when called, so that a caller may point it elsewhere.
"""

import os
from pathlib import Path

DATASETS = ("hmof", "fairmof")
SPLITS = ("train", "val", "test")
HOME = Path(os.environ.get("MOFSOLVER_HOME", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("MOFSOLVER_DATA", HOME / "data"))
DATASET = os.environ.get("MOFSOLVER_DATASET", "hmof")
assert DATASET in DATASETS, f"MOFSOLVER_DATASET={DATASET}"

PANELS = HOME / "panels"
RESULTS = Path(os.environ.get("MOFSOLVER_RESULTS", HOME / "results"))
WEIGHTS = Path(os.environ.get("MOFSOLVER_WEIGHTS", DATA / "weights"))
UMOF_MH = WEIGHTS / "uMOF-MH.model"
MACE_PYTHON = os.environ.get("MOFSOLVER_MACE_PYTHON", "python")  # the energies and relaxations run there


def records(dataset: str = DATASET) -> Path:
    return DATA / dataset / "records"


def model_records(dataset: str = DATASET) -> Path:
    """Records Topology MiDi and the placement read. Fair-MOF: the version before the last de-duplication, on which the
    model was trained and whose indices its caches use (the evaluation reads `records`); hMOF-100: the same records."""
    return DATA / "fairmof" / "records_before_last_dedup" if dataset == "fairmof" else records(dataset)


def cache(dataset: str = DATASET) -> Path:
    return DATA / dataset / "cache"


def lattice(dataset: str = DATASET) -> Path:
    return DATA / dataset / "lattice"


def runs(dataset: str = DATASET) -> Path:
    return DATA / dataset / "runs"
