# json_lines.py
"""Files of one JSON object per line, gzip-compressed when the name ends in .gz."""

import gzip
import json
from collections.abc import Iterable
from pathlib import Path


def open_text(path: str | Path, mode: str = "rt") -> object:
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode.replace("t", ""))  # noqa: SIM115


def read_json_lines(path: str | Path) -> list[dict]:
    with open_text(path) as handle:
        return [json.loads(line) for line in handle]


def write_json_lines(path: str | Path, rows: Iterable[dict]) -> None:
    with open_text(path, "wt") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
