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


def test_agreement_shares_the_probability_between_the_candidates() -> None:
    """Invalid calculations are ignored, and a claim without a valid one has no agreement."""
    from src.calculator import agreement
    claim = "In Acme's 2012 annual report, revenue grew by 20.0%."
    right, wrong = "subtract(120, 100), divide(#0, 100)", "subtract(150, 100), divide(#0, 100)"
    assert agreement(claim, [(wrong, 0.3), (right, 0.1), ("subtract(", 0.5)]) == pytest.approx(0.25)
    assert agreement(claim, [("subtract(", 0.5)]) is None


def test_best_share_supports_true_claims_whose_first_calculation_is_wrong() -> None:
    """The share is placed between the agreement of true and false claims."""
    from src.candidates import accuracy, best_share
    rows = [{"label": 1, "agreement": 0.4, "first": False}, {"label": 0, "agreement": 0.05, "first": False},
            {"label": 1, "agreement": 0.9, "first": True}, {"label": 0, "agreement": None, "first": None}]
    assert accuracy(rows, None) == 0.75
    assert accuracy(rows, best_share(rows)) == 1.0


def test_a_difference_of_unit_does_not_refute_a_claim() -> None:
    """Reports are often written in millions."""
    claim = "In Acme's 2012 annual report, the change in revenue was 14,000,000."
    assert check(claim, "subtract(29, 15)").supported
    assert not check(claim, "subtract(29, 15)", units=False).supported
    assert not check(claim, "subtract(29, 14)").supported


def test_claimed_number_in_free_text_is_not_the_year() -> None:
    """Users do not always follow the template of the dataset."""
    assert claimed_number("Aon's operating income reached 1,314 million in 2011.") == "1,314"
    with pytest.raises(ValueError):
        claimed_number("In Aon's 2011 annual report, business was good.")
