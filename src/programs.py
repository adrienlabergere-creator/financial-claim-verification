"""Parse and execute FinQA reasoning programs, e.g. ``subtract(5, 3), divide(#0, 3)``."""

from __future__ import annotations

import re

Step = tuple[str, str, str]
_STEP = re.compile(r"([a-z_]+)\((.*?), ([^,]*?)\)(?:, |$)")


def to_number(text: str) -> float:
    """Convert a FinQA operand or table cell to a float ('5%' -> 0.05, 'const_m1' -> -1).

    Raises:
        ValueError: if the text holds no usable number.
    """
    text = text.strip()
    if text.startswith("const_"):
        return float(text[6:].replace("m", "-"))
    text = re.sub(r"\(.*?\)", " ", text) if re.search(r"\d.*\(", text) else text
    text = text.replace("$", "").replace(",", "").replace(" ", "")
    if text.endswith("%"):
        return float(text[:-1]) / 100
    return float(text)


def parse_program(program: str) -> list[Step]:
    """Split a program into (operation, argument 1, argument 2) steps."""
    steps = [(m[1], m[2].strip(), m[3].strip()) for m in _STEP.finditer(program)]
    if not steps or len(steps) != program.count("("):
        raise ValueError(f"Cannot parse program: {program}")
    return steps


def execute(steps: list[Step]) -> float:
    """Run arithmetic steps and return the last result (table operations are rejected)."""
    results: list[float] = []
    for op, *raw in steps:
        a, b = (results[int(x[1:])] if x.startswith("#") else to_number(x) for x in raw)
        if op == "add":
            value = a + b
        elif op == "subtract":
            value = a - b
        elif op == "multiply":
            value = a * b
        elif op == "divide":
            value = a / b
        else:
            raise ValueError(f"Unsupported operation: {op}")
        results.append(value)
    return results[-1]
