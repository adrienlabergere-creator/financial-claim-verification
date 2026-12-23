"""Load the claims and assemble what a verifier reads: a claim and numbered passages."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
EVIDENCE_MODES = ("none", "gold", "retrieved")


@dataclass(frozen=True)
class Example:
    """One verifier input. ``label`` is 1 for SUPPORTED and 0 for REFUTED."""

    id: str
    claim: str
    evidence: str
    label: int


def load_jsonl(name: str) -> list[dict]:
    """Read a processed JSONL file."""
    with open(PROCESSED / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def load_corpus(split: str = "train") -> dict[str, str]:
    """Passage id -> text with its report title (the external test has its own corpus)."""
    name = "corpus_findver" if split == "findver" else "corpus"
    return {p["id"]: f"({p['title']}) {p['text']}" for p in load_jsonl(name)}


def select_passages(claim: dict, mode: str, retrieved: dict[str, list[str]], top_k: int,
                    add_gold: bool, rng: random.Random) -> list[str]:
    """Choose the passages shown with a claim.

    With ``add_gold`` (training only), missing gold passages replace the last retrieved ones
    and the order is shuffled, so that the model learns to find the evidence among distractors.
    """
    if mode not in EVIDENCE_MODES:
        raise ValueError(f"Unknown evidence mode: {mode}")
    if mode == "none":
        return []
    if mode == "gold":
        return list(claim["evidence"])
    ranked = retrieved[claim["id"]][:top_k]
    if not add_gold:
        return ranked
    gold = claim["evidence"][:top_k]
    chosen = gold + [p for p in ranked if p not in gold][:top_k - len(gold)]
    rng.shuffle(chosen)
    return chosen


def build_examples(split: str, mode: str, top_k: int = 10, add_gold: bool = False,
                   seed: int = 0, limit: int | None = None) -> list[Example]:
    """Create the verifier inputs of a split."""
    claims, corpus, rng = load_jsonl(f"claims_{split}")[:limit], load_corpus(split), random.Random(seed)
    retrieved: dict[str, list[str]] = {}
    if mode == "retrieved":
        retrieved = json.loads((PROCESSED / f"retrieved_{split}.json").read_text())
    out = []
    for claim in claims:
        ids = select_passages(claim, mode, retrieved, top_k, add_gold, rng)
        text = "\n".join(f"[{i}] {corpus[p]}" for i, p in enumerate(ids, 1))
        out.append(Example(claim["id"], claim["claim"], text, int(claim["label"] == "SUPPORTED")))
    return out
