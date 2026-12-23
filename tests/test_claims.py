"""Unit tests for program execution and claim generation."""

import random

import pytest

from src.claims import (Style, clean_text, flip, is_clearly_false, is_consistent, is_directional, match_roundness, number_errors, read_style,
                        render, set_direction, table_errors, to_template)
from src.programs import execute, parse_program, to_number


@pytest.mark.parametrize("text,expected", [("$ 1,234.5", 1234.5), ("12%", 0.12), ("const_m1", -1.0),
                                           ("const_1000", 1000.0), ("$ -23158 ( 23158 )", -23158.0)])
def test_to_number(text, expected):
    assert to_number(text) == pytest.approx(expected)


def test_growth_program():
    assert execute(parse_program("subtract(54.12, 43.64), divide(#0, 43.64)")) == pytest.approx(0.24015, abs=1e-5)


def test_unsupported_program_is_rejected():
    with pytest.raises(ValueError):
        execute(parse_program("table_max(total capital, none)"))


@pytest.mark.parametrize("question,expected", [
    ("what is the profit margin in 2018?", "the profit margin in 2018 is {x}"),
    ("what percentage of total purchase allocation is goodwill?", "{x} of total purchase allocation is goodwill"),
    ("in 2008 what was the net margin", "in 2008, the net margin was {x}"),
    ("by how much did net sales increase from 2016 to 2017?", "net sales increased by {x} from 2016 to 2017"),
    ("why is the information incorrect?", None)])
def test_to_template(question, expected):
    assert to_template(question) == expected


def test_clean_text_repairs_artefacts():
    assert clean_text("the company 2019s rate , 2.05% ( 2.05 % ) .") == "the company's rate, 2.05%."


def test_answer_must_match_program():
    assert read_style("24.0%", 0.24015) == (pytest.approx(24.015), Style(True, 1))
    assert read_style("380", 3.8) is None


def test_direction_follows_sign():
    assert set_direction("the increase in sales was {x}", -5.0) == ("the decrease in sales was {x}", 5.0)
    assert flip("sales increased by {x}", 5.0) == ("sales decreased by {x}", 5.0)
    assert flip("the change in sales was {x}", -5.0) == ("the change in sales was {x}", 5.0)


def test_wrong_period_reads_the_other_column():
    table = [["", "2018", "2017", "2016"], ["net income", "$ 12", "$ 10", "$ 8"], ["sales", "$ 100", "$ 90", "$ 80"]]
    errors = table_errors(parse_program("divide(12, 100)"), table, {1, 2})
    assert 10 / 90 in errors["wrong_period"]


def test_false_numbers_differ_after_rounding():
    style, rng = Style(True, 0), random.Random(0)
    assert not is_clearly_false(12.4, 12.0, style, "the margin was {x}")
    for value in number_errors(50.0, rng):
        if is_clearly_false(value, 50.0, style, "the margin was {x}"):
            assert render(value, style) != render(50.0, style)


def test_growth_with_wrong_base_is_rejected():
    table = [["", "amount"], ["2009", "372725"], ["2010", "265915"]]
    template = "the percent of decline in maturities from 2009 to 2010 was {x}"
    wrong = parse_program("subtract(265915, 372725), divide(#0, 265915)")
    right = parse_program("subtract(265915, 372725), divide(#0, 372725)")
    assert not is_consistent(template, wrong, -40.2, table, {1, 2})
    assert is_consistent(template, right, -28.7, table, {1, 2})


def test_no_fall_above_one_hundred_percent():
    assert not is_directional("the growth rate was {x}", 106.0, Style(True, 0))


def test_false_numbers_are_as_round_as_true_ones():
    assert match_roundness(26_787_779, 35_000_000, Style(False, 0)) == 27_000_000
    assert match_roundness(26.7, 35.0, Style(False, 1)) == 26.7


def test_claim_about_years_absent_from_the_operands_is_rejected():
    table = [["", "2017", "2016"], ["client deposits", "180149", "176693"]]
    steps = parse_program("subtract(180149, 176693), divide(#0, 176693)")
    assert not is_consistent("the percentage change from 2017 to 2018 is {x}", steps, 2.0, table, {1})
    assert is_consistent("the percentage change from 2016 to 2017 is {x}", steps, 2.0, table, {1})
