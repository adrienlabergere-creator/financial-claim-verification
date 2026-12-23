"""End-to-end pipeline: retrieve the evidence of a claim, then verify it with a calibrated confidence."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from models.advanced import EncoderVerifier
from src.dense import DenseEncoder
from src.preprocessing import PROCESSED, Example, load_jsonl
from src.run_retrieval import Fusion

MIN_WORDS, MAX_CHARS = 4, 600


class InvalidClaim(ValueError):
    """Raised with a user-friendly message when a text cannot be checked."""


@dataclass(frozen=True)
class Settings:
    """Choices made on the dev set."""

    model: str = "answerdotai/ModernBERT-base"
    weights: str = "checkpoints/modernbert.pt"
    max_length: int = 1536
    top_k: int = 10
    k1: float = 0.6
    b: float = 1.0
    dense_weight: float = 0.6
    page_weight: float = 0.25
    temperature: float = 1.0
    threshold: float = 0.5


@dataclass(frozen=True)
class Verdict:
    """Answer shown to the user."""

    claim: str
    label: str
    confidence: float
    p_supported: float
    passages: list[dict]
    retrieval_ms: float
    verification_ms: float


def validate(text: str, companies: list[str]) -> str:
    """Clean a claim, or explain why it cannot be checked."""
    claim = re.sub(r"\s+", " ", text or "").strip()
    if not claim:
        raise InvalidClaim("Please enter a claim.")
    if len(claim) > MAX_CHARS:
        raise InvalidClaim(f"Please keep the claim under {MAX_CHARS} characters.")
    if len(claim.split()) < MIN_WORDS:
        raise InvalidClaim("Please write a full sentence.")
    if not re.search(r"\d", claim):
        raise InvalidClaim("The claim needs a number: this system checks numerical claims.")
    if not any(re.search(rf"\b{re.escape(c.lower())}\b", claim.lower()) for c in companies):
        raise InvalidClaim("No known company found. Name one of the companies listed in the sidebar.")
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
        self.model = EncoderVerifier(settings.model, settings.max_length)
        self.model.model.load_state_dict(torch.load(root / settings.weights, map_location="cpu"))
        self.model.eval()
        self.size_mb = sum(p.numel() for p in self.model.parameters()) * 4 / 1e6

    def check(self, text: str) -> Verdict:
        """Verify one claim; below the threshold the system abstains."""
        s, claim = self.settings, validate(text, self.companies)
        start = time.perf_counter()
        signals = self.fusion.signals([{"claim": claim}], self.encoder.encode([claim], is_query=True))
        ids = self.fusion.rank(signals, s.dense_weight, s.page_weight, s.top_k)[0]
        middle = time.perf_counter()
        shown = [self.passages[i] for i in ids]
        evidence = "\n".join(f"[{n}] ({p['title']}) {p['text']}" for n, p in enumerate(shown, 1))
        with torch.no_grad():
            logits = self.model([Example("", claim, evidence, 0)]).float().numpy()[0]
        p = float(softmax(logits / s.temperature)[1])
        confidence = max(p, 1 - p)
        label = "UNSURE" if confidence < s.threshold else "SUPPORTED" if p >= 0.5 else "REFUTED"
        return Verdict(claim, label, confidence, p, shown, 1000 * (middle - start), 1000 * (time.perf_counter() - middle))
