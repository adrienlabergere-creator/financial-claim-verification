"""Unit tests for the calculator that decides claims."""

import pytest

from src.calculator import canonical_program, check, claimed_number

UP = "In Aon's 2011 annual report, the increase in income from 2010 to 2011 was 10.1%."
DOWN = UP.replace("increase", "decrease")


@pytest.mark.parametrize("claim,number", [
    (UP, "10.1%"), ("In X's 2001 annual report, 57.5% of total debt are due after 5 years.", "57.5%"),
    ("In X's 2001 annual report, sales increased by 5.2% from 2000 to 2001.", "5.2%"),
    ("In X's 2001 annual report, the change was -1,250.", "-1,250")])
def test_claimed_number(claim, number):
    assert claimed_number(claim) == number


def test_direction_matters():
    program = "subtract(1314, 1194), divide(#0, 1194)"
    assert check(UP, program).supported is True
    assert check(DOWN, program).supported is False


def test_falls_are_written_new_minus_old():
    claim = "In X's 2001 annual report, the decrease in sales was 20."
    assert canonical_program(claim, "subtract(100, 80)") == "subtract(80, 100)"
    assert check(claim, "subtract(80, 100)").supported is True


@pytest.mark.parametrize("program", ["", "no idea", "divide(1, 0)", "table_max(a, none)", "add(#3, 1)"])
def test_invalid_programs_give_no_answer(program):
    assert check(UP, program).supported is None


def test_one_version_of_each_pair_is_kept():
    pytest.importorskip("torch")
    from src.preprocessing import Example
    from src.train_calculator import one_per_pair

    examples = [Example(f"{i}-{v}", "", "", 0) for i in range(20) for v in "TF"]
    kept = one_per_pair(examples, 0)
    assert len(kept) == 20 and len({e.id[:-2] for e in kept}) == 20
    assert {e.id[-1] for e in kept} == {"T", "F"}
