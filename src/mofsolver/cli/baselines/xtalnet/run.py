# run.py
"""The released XtalNet (third_party/xtalnet), its hydra command line unchanged, with the patches of compatibility,
edge-budget batching of the training split (MOFSOLVER_BUDGET), the peak memory of every step (MOFSOLVER_MEMPROF), and
only the three best checkpoints and the last one kept (MOFSOLVER_SAVE_TOP_K; the released callback keeps one every
five epochs).

    python -m mofsolver.cli.baselines.xtalnet.run <hydra overrides>
"""

import os

from mofsolver.baselines.xtalnet import compatibility

compatibility.apply()
from xtalnet import run as released  # noqa: E402  (imported after the patches, as in the compared runs)
from xtalnet.pl_data import datamodule  # noqa: E402, F401  (imported here, as in the compared runs)


class ModelCheckpoint(released.ModelCheckpoint):  # the released name: Lightning keys the callback state by it
    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs["save_top_k"] = int(os.environ.get("MOFSOLVER_SAVE_TOP_K", 3))
        super().__init__(*args, **kwargs)


def main() -> None:
    released.ModelCheckpoint = ModelCheckpoint
    if budget := os.environ.get("MOFSOLVER_BUDGET"):
        compatibility.batch_training_split(int(budget))
    if path := os.environ.get("MOFSOLVER_MEMPROF"):
        compatibility.profile_memory(path)
    released.main()


if __name__ == "__main__":
    main()
