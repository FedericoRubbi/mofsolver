# test_code_style.py
"""Structural conventions: file-name header on every Python file, module length, one class per module; the
library defines and the programs of mofsolver.cli and scripts/python run."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "mofsolver"
MAX_LINES = 150
MODULES = sorted([*PACKAGE.rglob("*.py"), *(ROOT / "scripts" / "python").rglob("*.py")])
ALL_PYTHON = sorted([*MODULES, *(ROOT / "tests").rglob("*.py"), ROOT / "docs" / "thesis_map.py"])
LIBRARY = sorted(path for path in PACKAGE.rglob("*.py") if "cli" not in path.relative_to(PACKAGE).parts)


@pytest.mark.parametrize("path", ALL_PYTHON, ids=lambda path: str(path.relative_to(ROOT)))
def test_file_header(path: Path) -> None:
    lines = path.read_text().splitlines()
    assert lines and lines[0] == f"# {path.name}"


@pytest.mark.parametrize("path", MODULES, ids=lambda path: str(path.relative_to(ROOT)))
def test_module_conventions(path: Path) -> None:
    source = path.read_text()
    lines = source.splitlines()
    assert len(lines) <= MAX_LINES
    classes = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)]
    assert len(classes) <= 1


@pytest.mark.parametrize("path", LIBRARY, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_library_runs_nothing(path: Path) -> None:
    """No library module has a __main__ block or parses arguments."""
    source = path.read_text()
    assert '__name__ == "__main__"' not in source
    assert "argparse" not in source
