# test_thesis_map.py
"""Every code reference of the thesis map exists and the written map is up to date."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_map() -> None:
    module = runpy.run_path(str(ROOT / "docs/thesis_map.py"))
    assert (ROOT / "docs/THESIS_MAP.md").read_text() == module["render"]()
