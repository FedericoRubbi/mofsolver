# placement_settings.py
"""The settings of a placement run over a panel."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlacementSettings:
    panel: str  # cache/panel_<panel>.json
    dims: str  # periodic dimensions kept, comma-separated
    limit: int | None  # first instances of the panel
    cell: str  # true | pred
    connectivity: str  # reference, or the .npz of a connectivity sampling
    init: str  # random | oracle | the .npz of a placement sampling
    starts: int
    steps: int  # of the geometric refinement
    lr: float
    noise: float  # of the oracle starts, in A
    seed: int
    workers: int
    out: str
