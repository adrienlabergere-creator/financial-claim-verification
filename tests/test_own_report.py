"""Tests of the reading of a report given by the user."""

import numpy as np
import pytest

from src.inference import validate
from src.own_report import OwnReport, header, read_page, read_pages

PAGE = """Consolidated statements (in millions)
Years ended September 2025 2024
Operating income $ 133,050 $ 123,216
Other income, net (321) 269
Gross margin rate 46.9% 46.2%
The company opened 12 stores. Nothing else happened."""


class FakeEncoder:
    """Unit vectors, so that the test needs no model."""

    def encode(self, texts, is_query=False):
        return np.full((len(texts), 4), 0.5, np.float32)


def test_rows_get_the_years_of_the_header():
    found = read_page(PAGE)
    assert found[:3] == ["operating income | 2025: 133050; 2024: 123216", "other income, net | 2025: -321; 2024: 269",
                         "gross margin rate | 2025: 46.9%; 2024: 46.2%"]
    assert any("12 stores" in p for p in found)
    assert not any("nothing" in p for p in found)


def test_a_row_of_values_is_not_a_header():
    assert header("Operating income 133,050 123,216") == []
    assert header("2025 2024 2023") == ["2025", "2024", "2023"]


def test_small_report_can_be_searched():
    report = OwnReport(read_pages(PAGE.encode(), "a.txt"), "Apple 2025", FakeEncoder(), 0.6, 1.0)
    signals = report.fusion.signals([{"claim": "operating income grew by 8%"}], FakeEncoder().encode(["x"]))
    assert "operating income" in report.passages[report.fusion.rank(signals, 0.6, 0.25, 20)[0][0]]["text"]


def test_empty_report_is_refused():
    with pytest.raises(ValueError):
        OwnReport(["no number here"], "x", FakeEncoder(), 0.6, 1.0)


def test_any_company_is_accepted_with_its_own_report():
    assert validate("Tesla sales rose by 10% in 2025", None)
