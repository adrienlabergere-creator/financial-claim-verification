"""Turn any report (PDF or text) into the passages that the pipeline reads: sentences and table rows."""

from __future__ import annotations

import io
import re

import numpy as np

from src.dense import DenseEncoder
from src.run_retrieval import Fusion

YEAR = re.compile(r"^(?:19|20)\d\d$")
CELL = re.compile(r"^-?\d[\d,]*(?:\.\d+)?%?$")
MAX_PASSAGES = 20_000


def cells(line: str) -> tuple[str, list[str]]:
    """Split a line into its label and the numbers that end it; (321) is read as -321."""
    line = re.sub(r"\(\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(%?)\s*\)", r" -\1\2 ", line)
    tokens = re.sub(r"[$|\t]|(?<=\s)[—–](?=\s)", " ", line).split()
    values: list[str] = []
    while tokens and CELL.match(tokens[-1]):
        values.insert(0, tokens.pop().replace(",", ""))
    return " ".join(tokens), values


def header(line: str) -> list[str]:
    """Years of a line such as '2025 2024 2023' or 'Years ended September 30, 2025 2024'."""
    label, values = cells(line)
    years = [v for v in values if YEAR.match(v)]
    return years if len(years) >= 2 and len(years) >= len(values) - 1 and len(label.split()) <= 12 else []


def read_page(text: str) -> list[str]:
    """Passages of one page: 'label | 2025: 133050; 2024: 123216' for a table row, else sentences with a number."""
    rows, prose, years = [], [], []
    for line in text.splitlines():
        found = header(line)
        if found:
            years = found
            continue
        label, values = cells(line)
        if years and len(values) == len(years) and re.search("[A-Za-z]", label):
            rows.append(f"{label.lower().rstrip(' .:')} | " + "; ".join(f"{y}: {v}" for y, v in zip(years, values)))
        else:
            prose.append(line.strip())
    sentences = re.split(r"(?<=[a-z%)\d][.!?])\s+(?=[A-Z])", " ".join(prose))
    return rows + [s.strip().lower()[:600] for s in sentences if re.search(r"\d", s) and len(s.split()) >= 4]


def read_pages(data: bytes, name: str) -> list[str]:
    """Text of each page of a PDF or text file."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
    return data.decode("utf-8", errors="replace").split("\f")


class OwnReport:
    """A report given by the user, indexed in the same way as the corpus."""

    def __init__(self, pages: list[str], title: str, encoder: DenseEncoder, k1: float, b: float) -> None:
        """Cut the pages into passages and index them."""
        found = [{"id": f"own/page_{n}.pdf#{i}", "title": title, "text": text}
                 for n, page in enumerate(pages, 1) for i, text in enumerate(read_page(page))][:MAX_PASSAGES]
        if not found:
            raise ValueError("No sentence or table row with a number was found in this report.")
        self.passages = {p["id"]: p for p in found}
        vectors = np.asarray(encoder.encode([f"{p['title']} {p['text']}" for p in found]), np.float32)
        self.fusion = Fusion(found, vectors, k1, b)
