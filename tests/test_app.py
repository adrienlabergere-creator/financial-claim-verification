"""Tests of the demo inputs: invalid claims must give a clear message, never a crash."""

import pytest

from src.inference import InvalidClaim, validate

COMPANIES = ["Aon", "Apple"]


@pytest.mark.parametrize("text", ["", "   ", "Aon 2011", "Aon grew a lot last year", "In 2011, Tesla sales rose by 10%",
                                  "Aon 1 " + "x" * 700, None])
def test_invalid_claims_are_explained(text):
    with pytest.raises(InvalidClaim):
        validate(text, COMPANIES)


def test_valid_claim_is_cleaned():
    assert validate("  In Aon's 2011 report,\n income rose by 10%. ", COMPANIES) == "In Aon's 2011 report, income rose by 10%."
