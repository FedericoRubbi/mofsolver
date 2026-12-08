# reflection_lists.py
"""Lists written by the Reflection Transformer (write_lists): per structure the greedy list and K sampled lists, as
tokens."""

from pathlib import Path

import numpy as np

from .reflection_tokens import decode

GREEDY = -1


class ReflectionLists:
    def __init__(self, path: str | Path) -> None:
        self.arrays = dict(np.load(path))  # materialised: the members of an npz decompress at every access
        self.ids = [str(identity) for identity in self.arrays["ids"]]
        self.sample_count = self.arrays["toks_samp"].shape[0]

    def decoded(self, structure: int, sample: int = GREEDY) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(hkl [n, 3] int64, 2theta [n], I [n]) of the greedy list or of one sample."""
        if sample == GREEDY:
            token_rows, count = self.arrays["toks_greedy"][structure], self.arrays["n_greedy"][structure]
        else:
            token_rows, count = self.arrays["toks_samp"][sample, structure], self.arrays["n_samp"][sample, structure]
        hkl, two_theta, intensity = decode(token_rows.astype(np.int64), int(count))
        return hkl.astype(np.int64), two_theta, intensity

    def all_decoded(self, structures: int, samples: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The greedy list then the first `samples` samples of each of the first `structures` structures."""
        return [self.decoded(i, k) for i in range(structures) for k in [GREEDY, *range(samples)]]
