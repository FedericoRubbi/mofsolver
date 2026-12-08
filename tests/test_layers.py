# test_layers.py
"""The packages of mofsolver form layers: a module imports only the layers before its own in LAYERS (and mofsolver.cli
imports any). The layers follow the order of the parent packages: utils, core, evaluation, models, assembly, baselines.
A module belongs to the longest layer that prefixes its name."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "mofsolver"
LAYERS = (
    "paths",
    "utils.io",
    "utils.parallel",
    "core.geometry",
    "core.graphs",
    "core.chemistry",
    "core.crystal",
    "core.diffraction",
    "core.lattice",
    "core.representation",
    "evaluation.benchmark",
    "evaluation.metrics",
    "models.nn",
    "models.training",
    "models",
    "assembly.placement",
    "assembly.relaxation",
    "baselines",
)
RANK = {name: rank for rank, name in enumerate(LAYERS)}


def layer(module: list[str]) -> str | None:
    """The layer of a module name relative to mofsolver, None for mofsolver.cli and the package itself."""
    for length in range(len(module), 0, -1):
        if ".".join(module[:length]) in RANK:
            return ".".join(module[:length])
    return None


def imported_layers(path: Path) -> set[str]:
    """Layers of the mofsolver modules that a module imports."""
    parts = path.relative_to(PACKAGE).with_suffix("").parts
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            module = list(parts[: len(parts) - node.level]) + (node.module.split(".") if node.module else [])
        elif (node.module or "").split(".")[0] == "mofsolver":
            module = node.module.split(".")[1:]
        else:
            continue
        found = {layer(module) or layer([*module, alias.name]) for alias in node.names}
        out |= found - {None}
    return out


def modules_of(name: str) -> list[Path]:
    """Modules whose layer is name."""
    return [
        path
        for path in sorted(PACKAGE.rglob("*.py"))
        if layer(list(path.relative_to(PACKAGE).with_suffix("").parts)) == name
    ]


@pytest.mark.parametrize("name", LAYERS)
def test_layer(name: str) -> None:
    modules = modules_of(name)
    assert modules, name
    for path in modules:
        upward = {other for other in imported_layers(path) if RANK[other] > RANK[name]}
        assert not upward, f"{path.relative_to(PACKAGE)} imports {sorted(upward)}"
