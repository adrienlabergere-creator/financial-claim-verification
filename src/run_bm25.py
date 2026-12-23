"""Tune BM25 on the dev claims, then report it once on the test claims.

Usage: python -m src.run_bm25
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from src.retrieval import BM25, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (1, 3, 5, 10, 20)


def load(name: str) -> list[dict]:
    """Read a processed JSONL file."""
    return [json.loads(line) for line in open(ROOT / "data" / "processed" / f"{name}.jsonl")]


def evaluate(index: BM25, ids: list[str], claims: list[dict]) -> dict[str, float]:
    """Average ranking metrics, at passage and page level."""
    rows, start = [], time.perf_counter()
    for claim in claims:
        ranked = [ids[i] for i, _ in index.search(claim["claim"], max(CUTOFFS))]
        pages = [pid.split("#")[0] for pid in ranked]
        row = {f"recall@{k}": recall_at_k(ranked, claim["evidence"], k) for k in CUTOFFS}
        row |= {f"all_evidence@{k}": float(set(claim["evidence"]) <= set(ranked[:k])) for k in CUTOFFS}
        row |= {f"page@{k}": float(claim["page"] in pages[:k]) for k in CUTOFFS}
        rows.append(row | {"mrr": reciprocal_rank(ranked, claim["evidence"])})
    out = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    return out | {"ms_per_query": round(1000 * (time.perf_counter() - start) / len(claims), 1)}


def main() -> None:
    """Grid search on dev, one evaluation on test."""
    corpus = load("corpus")
    ids = [p["id"] for p in corpus]
    dev, test, results = load("claims_dev"), load("claims_test"), {"dev": []}
    plain = [p["text"] for p in corpus]
    titled = [f"{p['title']} {p['text']}" for p in corpus]
    results["dev_without_title"] = evaluate(BM25(plain), ids, dev)
    for k1, b in itertools.product((0.6, 0.9, 1.2, 1.5, 2.0), (0.0, 0.25, 0.5, 0.75)):
        results["dev"].append({"k1": k1, "b": b, **evaluate(BM25(titled, k1, b), ids, dev)})
    best = max(results["dev"], key=lambda r: r["recall@10"])
    results["best"] = {"k1": best["k1"], "b": best["b"]}
    results["test"] = evaluate(BM25(titled, best["k1"], best["b"]), ids, test)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "bm25.json").write_text(json.dumps(results, indent=2))
    default = next(r for r in results["dev"] if (r["k1"], r["b"]) == (1.5, 0.75))
    for name, r in (("dev, no title", results["dev_without_title"]), ("dev, default", default), ("dev, best", best), ("test", results["test"])):
        print(name, r)


if __name__ == "__main__":
    main()
