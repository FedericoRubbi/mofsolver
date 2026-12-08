# legacy_names.py
"""Parameter names of version 1.0.0 checkpoints mapped to the current ones by ordered regular-expression rules."""

import re


class LegacyNames:
    def __init__(self, renames: list[tuple[str, str]]) -> None:
        self.renames = renames

    def name(self, key: str) -> str:
        for pattern, replacement in self.renames:
            key = re.sub(pattern, replacement, key)
        return key

    def state(self, state: dict) -> dict:
        """The state dictionary with current names (unchanged when it already has them)."""
        return {self.name(key): value for key, value in state.items()}
