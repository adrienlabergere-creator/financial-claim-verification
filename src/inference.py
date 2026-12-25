"""End-to-end pipeline: retrieve the evidence, write the calculation, execute it, compare."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from models.utils import size_in_mb
from src.calculator import agreement, check, claimed_number
from src.dense import DenseEncoder
from src.evaluation import reliability
from src.own_report import OwnReport
from src.preprocessing import PROCESSED, Example, load_jsonl
from src.programs import execute, parse_program
from src.run_retrieval import Fusion
from src.train_calculator import ProgramWriter

MIN_WORDS, MAX_CHARS = 4, 600


class InvalidClaim(ValueError):
    """Raised with a user-friendly message when a text cannot be checked."""


@dataclass(frozen=True)
class Settings:
    """Choices made on the dev set."""

    model: str = "Qwen/Qwen3-1.7B"
    weights: str = "checkpoints/calculator.pt"
    lora_rank: int = 16
    max_length: int = 1536
    top_k: int = 10
    k1: float = 0.6
    b: float = 1.0
    dense_weight: float = 0.6
    page_weight: float = 0.25
    beams: int = 5
    share: float = 0.2
    reliability: dict = field(default_factory=lambda: {"supported": [0.0, 1.0], "refuted": [0.0, 1.0]})
    threshold: float = 0.7


@dataclass(frozen=True)
class Verdict:
    """Answer shown to the user."""

    claim: str
    label: str
    confidence: float
    program: str
    steps: list[str]
    claimed: str
    computed: float | None
    passages: list[dict]
    candidates: list[dict]
    retrieval_ms: float
    verification_ms: float


def explain(program: str) -> list[str]:
    """Write a calculation step by step, e.g. '1314 - 1194 = 120'."""
    symbols = {"add": "+", "subtract": "−", "multiply": "×", "divide": "÷"}
    try:
        steps = parse_program(program)
        values = [execute(steps[:i + 1]) for i in range(len(steps))]
    except (ValueError, ZeroDivisionError, IndexError, OverflowError):
        return []

    def number(value: float) -> str:
        return f"{value:,.0f}" if abs(value) >= 1e5 else f"{value:,.6g}"

    def show(argument: str) -> str:
        if argument.startswith("#"):
            return number(values[int(argument[1:])])
        return argument.replace("const_m", "-").replace("const_", "")

    return [f"{show(a)} {symbols[op]} {show(b)} = {number(v)}" for (op, a, b), v in zip(steps, values)]


def validate(text: str, companies: list[str] | None) -> str:
    """Clean a claim, or explain why it cannot be checked. Without a list, any company is accepted."""
    claim = re.sub(r"\s+", " ", text or "").strip()
    if not claim:
        raise InvalidClaim("Please enter a claim.")
    if len(claim) > MAX_CHARS:
        raise InvalidClaim(f"Please keep the claim under {MAX_CHARS} characters.")
    if len(claim.split()) < MIN_WORDS:
        raise InvalidClaim("Please write a full sentence.")
    try:
        claimed_number(claim)
    except ValueError:
        raise InvalidClaim("The claim needs a number to check, besides the year.") from None
    if companies is not None and not any(re.search(rf"\b{re.escape(c.lower())}\b", claim.lower()) for c in companies):
        raise InvalidClaim("No known company found. Name one of the companies listed in About the system, or add your own report.")
    return claim


class ClaimVerifier:
    """Loads the indexes and the model once, then checks claims."""

    def __init__(self, settings: Settings = Settings(), root: Path | None = None) -> None:
        """Load everything needed at inference time."""
        self.settings = settings
        root = root or Path(__file__).resolve().parents[1]
        corpus = load_jsonl("corpus")
        self.passages = {p["id"]: p for p in corpus}
        self.companies = sorted({p["title"].rsplit(" ", 1)[0] for p in corpus})
        vectors = np.load(PROCESSED / "corpus_vectors.npy").astype(np.float32)
        self.fusion = Fusion(corpus, vectors, settings.k1, settings.b)
        self.encoder = DenseEncoder()
        weights = torch.load(root / settings.weights, map_location="cpu")
        self.model = ProgramWriter(settings.model, settings.max_length, settings.lora_rank, load_in_4bit=False)
        missing = set(weights) - set(dict(self.model.model.named_parameters()))
        if missing:
            raise ValueError(f"{len(missing)} weights do not match the model")
        self.model.model.load_state_dict(weights, strict=False)
        self.model.model = self.model.model.merge_and_unload()  # faster than applying the adapters at each step
        if torch.cuda.is_available():
            self.model.cuda()
        self.size_mb = size_in_mb(self.model)

    def read(self, pages: list[str], title: str) -> OwnReport:
        """Index a report given by the user."""
        return OwnReport(pages, title, self.encoder, self.settings.k1, self.settings.b)

    def check(self, text: str, report: OwnReport | None = None) -> Verdict:
        """Verify one claim in the corpus, or in the report given by the user.

        The system abstains when the verdict has too little chance of being right.
        """
        s, claim = self.settings, validate(text, None if report else self.companies)
        fusion, passages = (report.fusion, report.passages) if report else (self.fusion, self.passages)
        start = time.perf_counter()
        signals = fusion.signals([{"claim": claim}], self.encoder.encode([claim], is_query=True))
        ids = fusion.rank(signals, s.dense_weight, s.page_weight, s.top_k)[0]
        middle = time.perf_counter()
        shown = [passages[i] for i in ids]
        evidence = "\n".join(f"[{n}] ({p['title']}) {p['text']}" for n, p in enumerate(shown, 1))
        found = self.model.write_many([Example("", claim, evidence, 0)], 1, s.beams)[0]
        share = agreement(claim, found)
        supported = share is not None and share >= s.share
        checked = [(program, p, check(claim, program)) for program, p in found]
        behind = [c for c in checked if c[2].supported is not None and c[2].supported == supported]
        program, _, result = behind[0] if behind else checked[0]
        confidence = float(reliability(np.array(sum(p for _, p, _ in behind)), np.array(supported), s.reliability))
        unsure = share is None or confidence < s.threshold
        label = "UNSURE" if unsure else "SUPPORTED" if supported else "REFUTED"
        candidates = [{"steps": explain(x), "probability": p, "computed": r.computed, "confirms": r.supported}
                      for x, p, r in checked]
        return Verdict(claim, label, confidence, program, explain(program), result.claimed, result.computed, shown, candidates,
                       1000 * (middle - start), 1000 * (time.perf_counter() - middle))
