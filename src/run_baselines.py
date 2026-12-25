"""Run the two baselines on CPU and save their predictions like the other verifiers.

Usage: python -m src.run_baselines
"""

from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from models.baseline import NumberSearch, claim_only_classifier
from src.preprocessing import PROCESSED, load_corpus, load_jsonl, select_passages

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def save(run: str, split: str, mode: str, claims: list[dict], logits: np.ndarray) -> float:
    """Store the scores of a run and return its accuracy."""
    labels = np.array([int(c["label"] == "SUPPORTED") for c in claims])
    (RUNS / run).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / run / f"{split}_{mode}.npz", ids=np.array([c["id"] for c in claims]), logits=logits, labels=labels)
    return round(float((logits.argmax(1) == labels).mean()), 4)


def run_claim_only(splits: dict[str, list[dict]]) -> dict:
    """Logistic regression that reads the claim but not the evidence; C is chosen on dev."""
    text = {s: [c["claim"] for c in claims] for s, claims in splits.items()}
    label = {s: np.array([int(c["label"] == "SUPPORTED") for c in claims]) for s, claims in splits.items()}
    grid = {c: claim_only_classifier(c).fit(text["train"], label["train"]) for c in (0.01, 0.1, 1.0, 10.0)}
    tuning = {str(c): round(float(m.score(text["dev"], label["dev"])), 4) for c, m in grid.items()}
    best = grid[max(grid, key=lambda c: tuning[str(c)])]
    # The same scores are stored as "retrieved" so that the run can be compared with the others.
    scores = {f"{s}_retrieved": save("claim_only", s, "retrieved", splits[s], best.predict_log_proba(text[s])) for s in ("dev", "test")}
    return {"run": "claim_only", "tuning_dev": tuning, "scores": scores}


def run_number_search(splits: dict[str, list[dict]]) -> dict:
    """Blind search over simple calculations; the number of passages is chosen on dev."""
    corpus = load_corpus()
    ranked = {s: json.loads((PROCESSED / f"retrieved_{s}.json").read_text()) for s in ("dev", "test")}

    def predict(model: NumberSearch, split: str, mode: str) -> np.ndarray:
        found = [model.supports(c["claim"], [corpus[p] for p in select_passages(c, mode, ranked[split], 10, False, None)])
                 for c in splits[split]]
        return np.array([[0.0, 1.0] if f else [1.0, 0.0] for f in found])

    labels = np.array([int(c["label"] == "SUPPORTED") for c in splits["dev"]])
    tuning = {f"passages={k} same_passage={same}": round(float((predict(NumberSearch(k, same), "dev", "retrieved").argmax(1) == labels).mean()), 4)
              for k, same in product((1, 2, 3, 5, 10), (True, False))}
    k, same = max(product((1, 2, 3, 5, 10), (True, False)), key=lambda x: tuning[f"passages={x[0]} same_passage={x[1]}"])
    model, scores, start = NumberSearch(k, same), {}, time.perf_counter()
    for split, mode in product(("dev", "test"), ("gold", "retrieved")):
        scores[f"{split}_{mode}"] = save("number_search", split, mode, splits[split], predict(model, split, mode))
    n = 2 * (len(splits["dev"]) + len(splits["test"]))
    return {"run": "number_search", "passages": k, "same_passage": same, "tuning_dev": tuning, "scores": scores,
            "ms_per_claim": round(1000 * (time.perf_counter() - start) / n, 2)}


def main() -> None:
    """Command line entry point."""
    splits = {s: load_jsonl(f"claims_{s}") for s in ("train", "dev", "test")}
    for report in (run_claim_only(splits), run_number_search(splits)):
        (RUNS / report["run"] / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
