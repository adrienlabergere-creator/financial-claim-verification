"""Turn FinQA question/answer pairs into true and false financial claims."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from src.programs import Step, execute, to_number

SWAP = {"increase": "decrease", "decrease": "increase", "growth": "decline",
        "decline": "growth", "increased": "decreased", "decreased": "increased",
        "grew": "declined", "declined": "grew"}
DOWN = {"decrease", "decline", "decreased", "declined"}
DIRECTION = re.compile(r"\b(" + "|".join(SWAP) + r")\b")
SIGNED = re.compile(r"\b(change|changed|growth rate|return|roi|variation)\b")
PAST = {"increase": "increased", "decrease": "decreased", "grow": "grew",
        "decline": "declined", "change": "changed"}
VERB = r"(was|is|were|are)"


@dataclass(frozen=True)
class Style:
    """How the number of a claim is written."""

    percent: bool
    decimals: int


def clean_text(text: str) -> str:
    """Repair FinQA tokenisation artefacts (spaces, duplicated percentages, apostrophes)."""
    text = re.sub(r"\\+n?", " ", text.lower())
    text = re.sub(r" 2019s\b", "'s", text)
    text = re.sub(r"\b(bankers|shareholders|stockholders|employees|directors|holders) 2019 ", r"\1' ", text)
    text = re.sub(r"\b201c ?| ?\b201d\b", '"', text)
    text = re.sub(r"\b(the|of|in) \1\b", r"\1", text)
    text = re.sub(r"(\d[\d.]*%) \( [\d.]+ % \)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" ([,.;:?)])", r"\1", text)
    return re.sub(r"([($]) ", r"\1", text).strip()


def to_template(question: str) -> str | None:
    """Rewrite a question as a statement with an ``{x}`` slot, or None if unsupported."""
    q = clean_text(question).rstrip("?>. ")
    prefix = ""
    m = re.match(r"^((?:in|for|as of|at|during|from|between|considering|on|since)\b.*?),? (what .*|by how .*)$", q)
    if m:
        prefix, q = m[1] + ", ", m[2]
    m = re.match(r"^what (?:percentage|percent|portion) of (.+)$", q)
    if m:
        parts = re.split(rf" {VERB} ", m[1])
        return f"{prefix}{{x}} of {parts[0]} {parts[1]} {parts[2]}" if len(parts) == 3 else None
    m = re.match(r"^(?:by )?(?:how much|what percentage|what percent) did (.+?) "
                 r"(increase|decrease|grow|decline|change)\b(.*)$", q)
    if m:
        return f"{prefix}{m[1]} {PAST[m[2]]} by {{x}}{m[3]}"
    m = re.match(rf"^what {VERB} (.+)$", q)
    if m and not re.search(r"\b(what|if|which|how|assuming|would)\b", m[2]):
        noun = m[2] if re.match(r"(the|a|an)\b", m[2]) else f"the {m[2]}"
        return f"{prefix}{noun} {m[1]} {{x}}"
    return None


def read_style(answer: str, value: float) -> tuple[float, Style] | None:
    """Match the annotated answer with the recomputed value; None if they disagree."""
    m = re.search(r"-?[\d,]*\.?\d+", answer.replace("$ ", "").replace("- ", "-"))
    if not m:
        return None
    shown = float(m[0].replace(",", ""))
    percent = "%" in answer
    decimals = min(len(m[0].split(".")[1]) if "." in m[0] else 0, 2)
    scaled = value * 100 if percent else value
    tolerance = 0.51 * 10 ** -decimals + 0.005 * abs(scaled)
    if abs(shown - scaled) > tolerance or scaled == 0:
        return None
    return scaled, Style(percent, decimals)


def render(value: float, style: Style) -> str:
    """Format a number the same way in true and false claims."""
    return f"{value:,.{style.decimals}f}" + ("%" if style.percent else "")


def match_roundness(candidate: float, truth: float, style: Style) -> float:
    """Give a false number as many trailing zeros as the true one (35,000,000 is not 26,787,779)."""
    digits = render(abs(truth), style).replace(",", "")
    zeros = len(digits) - len(digits.rstrip("0")) if style.decimals == 0 and not style.percent else 0
    return float(round(candidate, -zeros)) if zeros >= 2 else candidate


def set_direction(template: str, value: float) -> tuple[str, float] | None:
    """Make wording and sign agree ('increase of -5%' becomes 'decrease of 5%')."""
    if SIGNED.search(template):
        return template, value
    words = DIRECTION.findall(template)
    if len(words) > 1:
        return None
    if value > 0:
        return template, value
    if not words:
        return None
    if words[0] not in DOWN:
        template = DIRECTION.sub(SWAP[words[0]], template)
    return template, abs(value)


def is_directional(template: str, value: float, style: Style) -> bool:
    """Whether reversing the direction gives a credible claim (no fall of more than 100%)."""
    if style.percent and abs(value) >= 100:
        return False
    return bool(SIGNED.search(template) or DIRECTION.search(template))


def points_down(template: str, value: float) -> bool:
    """Whether the claim describes a fall."""
    m = DIRECTION.search(template)
    return value < 0 if SIGNED.search(template) or not m else m[0] in DOWN


def flip(template: str, value: float) -> tuple[str, float]:
    """Reverse the direction stated by a claim."""
    if SIGNED.search(template):
        return template, -value
    return DIRECTION.sub(lambda m: SWAP[m[0]], template), value


def _operand_year(table: list[list[str]], argument: str, rows: set[int]) -> str | None:
    """Year printed in the row label or column header of an operand, if unique."""
    years = set()
    for r, c in _cells(table, argument, rows):
        header = table[0][c] if c < len(table[0]) else ""
        years.update(re.findall(r"\b(?:19|20)\d\d\b", f"{table[r][0]} {header}"))
    return years.pop() if len(years) == 1 else None


def is_consistent(template: str, steps: list[Step], value: float, table: list[list[str]], rows: set[int]) -> bool:
    """Detect annotation mistakes: wrong base year in a growth rate, constant added to a sum."""
    if any(op == "add" and any(a.startswith("const_") for a in args) for op, *args in steps):
        return False
    is_growth = len(steps) == 2 and steps[0][0] == "subtract" and steps[1][:2] == ("divide", "#0")
    if not is_growth or not (SIGNED.search(template) or DIRECTION.search(template)):
        return True
    _, first, second = steps[0]
    base = steps[1][2]
    fall_as_positive = value > 0 and points_down(template, value) and base == first
    if base != second and not fall_as_positive:
        return False
    period = re.search(r"\b((?:19|20)\d\d)\b\D+(?:to|and|through)\D+\b((?:19|20)\d\d)\b", template)
    year = _operand_year(table, base, rows)
    return not period or year is None or year == min(period.groups())


def _cells(table: list[list[str]], argument: str, rows: set[int]) -> list[tuple[int, int]]:
    """Locate an operand inside the evidence rows of the table."""
    target, found = to_number(argument), []
    for r in sorted(rows):
        for c, cell in enumerate(table[r][1:], start=1):
            try:
                if abs(abs(to_number(cell)) - abs(target)) < 1e-9:
                    found.append((r, c))
            except ValueError:
                continue
    return found


def table_errors(steps: list[Step], table: list[list[str]], rows: set[int]) -> dict[str, list[float]]:
    """Results obtained when reading the wrong year (column) or the wrong line (row)."""
    located: dict[tuple[int, int], tuple[int, int]] = {}
    for i, (_, *args) in enumerate(steps):
        for j, arg in enumerate(args):
            if arg.startswith(("#", "const_")):
                continue
            cells = _cells(table, arg, rows)
            if len(cells) == 1:
                located[(i, j)] = cells[0]

    def rerun(moves: dict[tuple[int, int], tuple[int, int]]) -> float | None:
        new = [list(s) for s in steps]
        try:
            for (i, j), (r, c) in moves.items():
                value = to_number(table[r][c])
                if to_number(steps[i][j + 1]) > 0:
                    value = abs(value)
                new[i][j + 1] = repr(value)
            return execute([tuple(s) for s in new])
        except (ValueError, IndexError, ZeroDivisionError):
            return None

    out: dict[str, list[float]] = {"wrong_period": [], "wrong_line": []}
    columns = {c for _, c in located.values()}
    for shift in (-2, -1, 1, 2):
        if located and min(columns) + shift >= 1:
            out["wrong_period"].append(rerun({k: (r, c + shift) for k, (r, c) in located.items()}))
    lines = {r for r, _ in located.values()}
    for old in lines:
        for new_row in (old - 1, old + 1):
            if 1 <= new_row < len(table) and new_row not in lines:
                moves = {k: (new_row, c) for k, (r, c) in located.items() if r == old}
                out["wrong_line"].append(rerun(moves))
    return {k: [v for v in vals if v is not None] for k, vals in out.items()}


def formula_errors(steps: list[Step]) -> list[float]:
    """Results obtained with the wrong denominator."""
    if steps[-1][0] != "divide" or steps[-1][2].startswith("const_"):
        return []
    out = []
    if len(steps) == 2 and steps[0][0] == "subtract" and steps[1][1] == "#0":
        other = steps[0][1] if steps[1][2] == steps[0][2] else steps[0][2]
        out.append(execute([steps[0], ("divide", "#0", other)]))
    return out


def number_errors(value: float, rng: random.Random) -> list[float]:
    """Slightly wrong numbers, symmetric around the true one."""
    return [value * rng.uniform(1.08, 1.5) ** rng.choice((-1, 1)) for _ in range(6)]


def is_clearly_false(candidate: float, truth: float, style: Style, template: str) -> bool:
    """Reject false numbers that rounding or common sense would give away."""
    if render(candidate, style) == render(truth, style) or candidate * truth <= 0:
        return False
    if abs(abs(candidate) - abs(truth)) < max(0.05 * abs(truth), 2 * 10 ** -style.decimals):
        return False
    if template.startswith("{x} of") and abs(candidate) >= 100 and style.percent:
        return False
    return 1 / 20 < abs(candidate / truth) < 20
