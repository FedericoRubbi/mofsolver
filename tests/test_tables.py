# test_tables.py
"""The tables computed from the per-candidate results in results/ equal the stored rates (those printed in the thesis)."""
import json

import pytest

from mofsolver import paths
from mofsolver.evaluation.metrics.rates.thesis_rates import ThesisRates


@pytest.fixture(scope="module")
def rates() -> dict:
    return ThesisRates("hmof").rates()


def test_rates_equal_stored(rates: dict) -> None:
    stored = json.load(open(paths.RESULTS / "tables/hmof_test.json"))["rates"]
    assert rates.keys() == stored.keys()
    for row, d in stored.items():
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert rates[row][k] == pytest.approx(v, abs=1e-9), (row, k)


def test_headline_numbers(rates: dict) -> None:
    r = rates["mofsolver/relaxed"]
    assert [round(100 * r[k], 1) for k in ("V", "S", "N", "VSUN", "VSUNP")] == [98.3, 97.0, 94.6, 77.4, 46.2]
    assert round(100 * rates["xtalnet/relaxed"]["c_topo_K"], 1) == 22.5


def test_connectivity_columns_agree(rates: dict) -> None:
    """With left-handed cells mirrored, the score files and the canonical hashes give the same connectivity match."""
    for row, d in rates.items():
        if "c_topo" in d:
            assert d["topo"] == pytest.approx(d["c_topo"], abs=1e-9), row


def test_by_size() -> None:
    stored = json.load(open(paths.RESULTS / "tables/hmof_test.json"))["by_size"]
    assert ThesisRates("hmof").by_size() == stored


def test_fairmof_rates_equal_stored() -> None:
    stored = json.load(open(paths.RESULTS / "tables/fairmof_test.json"))["rates"]
    now = ThesisRates("fairmof").rates()
    assert now.keys() == stored.keys()
    for row, d in stored.items():
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert now[row][k] == pytest.approx(v, abs=1e-9), (row, k)
