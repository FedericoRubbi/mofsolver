# linker_registry.py
"""Registry of linker types: identity -> type record, stored as JSON."""

import json
from collections.abc import Iterable
from pathlib import Path

from .canonical_form import IDENTITY_VERSION

CANONICAL_KEYS = ("id", "version", "z", "edges")


class LinkerRegistry:
    """A type record holds the canonical graph ('z', 'edges') and the fields added by its producers (candidates,
    automorphisms, SMILES, ...). Adding an identity that is already present checks the stored canonical graph (hash
    collision check)."""

    def __init__(self) -> None:
        self.types: dict[str, dict] = {}

    def add(self, identity: str, canonical: dict, extra: dict | None = None) -> dict:
        if identity in self.types:
            stored = self.types[identity]
            if stored["z"] != canonical["z"] or stored["edges"] != canonical["edges"]:
                raise RuntimeError(f"identity collision on {identity}")
            return stored
        record = dict(
            id=identity, version=IDENTITY_VERSION, z=list(canonical["z"]), edges=[list(e) for e in canonical["edges"]]
        )
        record.update(extra or {})
        self.types[identity] = record
        return record

    def merge(self, other: "LinkerRegistry") -> None:
        for identity, record in other.types.items():
            self.add(identity, record, {key: value for key, value in record.items() if key not in CANONICAL_KEYS})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(dict(version=IDENTITY_VERSION, n_types=len(self.types), types=self.types)))

    @classmethod
    def load(cls, path: str | Path) -> "LinkerRegistry":
        registry = cls()
        registry.types = json.loads(Path(path).read_text())["types"]
        return registry

    @classmethod
    def load_merged(cls, paths: Iterable[str | Path]) -> "LinkerRegistry":
        registry = cls()
        for path in paths:
            registry.merge(cls.load(path))
        return registry
