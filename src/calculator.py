"""Decide a claim by comparing its number with the result of a predicted calculation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.claims import DIRECTION, DOWN, SIGNED
from src.programs import execute, parse_program

UNITS = (1.0, 100.0, 0.01, 1e3, 1e-3, 1e6, 1e-6)  # percent, thousands and millions
NUMBER = r"-?\d[\d,]*(?:\.\d+)?%?"


@dataclass(frozen=True)
class Check:
    """Result of a calculation: ``supported`` is None when nothing could be computed."""

    supported: bool | None
    claimed: str
    computed: float | None


def claimed_number(claim: str) -> str:
    """The number asserted by a claim (the first one in 'x% of ...', otherwise the last value)."""
    body = claim.split(" annual report, ", 1)[-1].strip().rstrip(".")
    m = re.match(rf"(?:.*, )?({NUMBER}) of ", body) or re.search(rf"\bby ({NUMBER})", body)
    if m:
        return m[1]
    found = re.findall(NUMBER, body)
    if " annual report, " not in claim:  # free text: a year is not the claimed number
        found = [n for n in found if not re.fullmatch(r"(19|20)\d\d", n)]
    if not found:
        raise ValueError("No number in the claim")
    return found[-1]


def describes_fall(claim: str) -> bool:
    """Whether the wording says that a quantity went down, with a positive number."""
    m = DIRECTION.search(claim.lower())
    return bool(m and m[0] in DOWN and not SIGNED.search(claim.lower()))


def canonical_program(claim: str, program: str) -> str:
    """Write every fall as 'new minus old', so that the sign of the result has one meaning.

    ``claim`` must be the true version of the claim.
    """
    steps = parse_program(program)
    if describes_fall(claim) and execute(steps) > 0 and steps[0][0] == "subtract":
        op, a, b = steps[0]
        steps[0] = (op, b, a)
    return ", ".join(f"{op}({a}, {b})" for op, a, b in steps)


def check(claim: str, program: str, units: bool = True) -> Check:
    """Execute a program and compare its result with the claimed number.

    With ``units``, results that differ only by the unit are accepted: a report in millions gives 14
    where a claim says 14,000,000.
    """
    shown = claimed_number(claim)
    try:
        value = execute(parse_program(program.strip()))
    except (ValueError, ZeroDivisionError, IndexError, OverflowError):
        return Check(None, shown, None)
    digits = shown.strip("%").replace(",", "")
    target = float(digits) * (-1 if describes_fall(claim) else 1)
    value *= 100 if shown.endswith("%") else 1
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    for unit in UNITS if units else UNITS[:1]:
        if abs(value * unit - target) <= 0.51 * 10 ** -decimals + 0.005 * abs(value * unit):
            return Check(True, shown, value * unit)
    return Check(False, shown, value)


def agreement(claim: str, candidates: list[tuple[str, float]], units: bool = True) -> float | None:
    """Share of the probability given to calculations that confirm the claim, None without a valid one."""
    checks = [(check(claim, program, units).supported, probability) for program, probability in candidates]
    valid = sum(p for supported, p in checks if supported is not None)
    return sum(p for supported, p in checks if supported) / valid if valid else None
