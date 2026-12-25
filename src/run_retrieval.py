"""Compare sparse, dense and hybrid retrieval; settings are chosen on dev, test is only reported.

Usage: python -m src.encode_corpus && python -m src.run_retrieval
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.dense import DenseEncoder
from src.preprocessing import PROCESSED, load_jsonl
from src.retrieval import BM25, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (1, 3, 5, 10, 20)
DEPTH = 200


def best(scores: np.ndarray, k: int) -> np.ndarray:
    """Indexes of the k highest scores, in any order."""
    return np.arange(len(scores)) if len(scores) <= k else np.argpartition(-scores, k)[:k]


class Fusion:
    """Scores every passage as a mix of BM25, dense similarity and page-level support."""

    def __init__(self, corpus: list[dict], vectors: np.ndarray, k1: float, b: float) -> None:
        """Keep the two indexes and the passage-to-page mapping."""
        self.ids = np.array([p["id"] for p in corpus])
        self.pages, self.page_of = np.unique([i.split("#")[0] for i in self.ids], return_inverse=True)
        self.bm25 = BM25([f"{p['title']} {p['text']}" for p in corpus], k1, b)
        self.vectors = vectors

    def signals(self, claims: list[dict], queries: np.ndarray) -> list[tuple[np.ndarray, ...]]:
        """For each claim: candidate passages with normalised sparse, dense and page scores."""
        out = []
        for claim, query in zip(claims, queries):
            sparse = np.zeros(len(self.ids), np.float32)
            hits = self.bm25.search(claim["claim"], 2000)
            index = np.array([i for i, _ in hits], int)
            sparse[index] = [s for _, s in hits]
            sparse /= max(sparse.max(), 1e-9)
            dense = self.vectors @ query
            dense = np.clip((dense - 0.5) / max(dense.max() - 0.5, 1e-9), 0, 1)
            pages = {}
            for name, score in (("sparse", sparse), ("dense", dense)):
                top = best(score, DEPTH)
                support = np.bincount(self.page_of[top], score[top], len(self.pages))
                pages[name] = support / max(support.max(), 1e-9)
            page = (pages["sparse"] + pages["dense"]) / 2
            top_pages = best(page, 30)
            candidates = np.unique(np.concatenate([best(sparse, DEPTH), best(dense, DEPTH),
                                                   np.nonzero(np.isin(self.page_of, top_pages))[0]]))
            out.append((candidates, sparse[candidates], dense[candidates], page[self.page_of[candidates]]))
        return out

    def rank(self, signals: list[tuple[np.ndarray, ...]], weight: float, page: float, k: int = 20) -> list[list[str]]:
        """Rank by (1 - weight) * sparse + weight * dense + page * page support."""
        out = []
        for candidates, sparse, dense, support in signals:
            score = (1 - weight) * sparse + weight * dense + page * support
            out.append(self.ids[candidates[np.argsort(-score, kind="stable")[:k]]].tolist())
        return out


def score(claims: list[dict], ranked: list[list[str]]) -> dict[str, float]:
    """Average ranking metrics at passage and page level."""
    out = {}
    for k in CUTOFFS:
        out[f"recall@{k}"] = np.mean([recall_at_k(r, c["evidence"], k) for c, r in zip(claims, ranked)])
        out[f"precision@{k}"] = np.mean([len(set(r[:k]) & set(c["evidence"])) / k for c, r in zip(claims, ranked)])
        out[f"all_evidence@{k}"] = np.mean([set(c["evidence"]) <= set(r[:k]) for c, r in zip(claims, ranked)])
        out[f"page@{k}"] = np.mean([c["page"] in {p.split("#")[0] for p in r[:k]} for c, r in zip(claims, ranked)])
    out["mrr"] = np.mean([reciprocal_rank(r, c["evidence"]) for c, r in zip(claims, ranked)])
    return {k: round(float(v), 4) for k, v in out.items()}


def main() -> None:
    """Tune on dev, report on test, store the passages given to the verifiers."""
    corpus, claims = load_jsonl("corpus"), {s: load_jsonl(f"claims_{s}") for s in ("train", "dev", "test")}
    vectors = np.load(PROCESSED / "corpus_vectors.npy").astype(np.float32)
    texts = [f"{p['title']} {p['text']}" for p in corpus]
    grid = {}
    for k1, b in itertools.product((0.6, 0.9, 1.2, 1.5, 2.0), (0.25, 0.5, 0.75, 1.0)):
        index = BM25(texts, k1, b)
        grid[k1, b] = float(np.mean([recall_at_k([corpus[i]["id"] for i, _ in index.search(c["claim"], 10)],
                                                 c["evidence"], 10) for c in claims["dev"]]))
    k1, b = max(grid, key=grid.get)
    fusion, encoder = Fusion(corpus, vectors, k1, b), DenseEncoder()
    signals = {s: fusion.signals(v, encoder.encode([c["claim"] for c in v], is_query=True)) for s, v in claims.items()}
    tuning = {}
    for weight, page in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), (0.0, 0.1, 0.25, 0.5, 1.0)):
        tuning[float(weight), page] = score(claims["dev"], fusion.rank(signals["dev"], weight, page))["recall@10"]
    hybrid = max((s for s in tuning if s[1] == 0), key=tuning.get)
    best = max(tuning, key=tuning.get)
    systems = {"bm25": (0.0, 0.0), "dense": (1.0, 0.0), "hybrid": hybrid, "hybrid_page": best}
    report: dict = {"bm25": {"k1": k1, "b": b}, "weights": systems, "scores": {}}
    ranked = {(n, s): fusion.rank(signals[s], *w) for n, w in systems.items() for s in ("dev", "test")}
    for (name, split), r in ranked.items():
        report["scores"].setdefault(split, {})[name] = score(claims[split], r)
    gains = {n: np.array([recall_at_k(r, c["evidence"], 10) for c, r in zip(claims["test"], ranked[n, "test"])]) for n in systems}
    true_only = np.array([c["label"] == "SUPPORTED" for c in claims["test"]])
    report["test_recall@10_vs_bm25"] = {
        n: {"gap": round(float((gains[n] - gains["bm25"]).mean()), 4),
            "wilcoxon_p_true_claims": float(wilcoxon(gains[n][true_only], gains["bm25"][true_only]).pvalue)}
        for n in systems if n != "bm25"}
    report["dev_grid_recall@10"] = {f"weight={w} page={p}": v for (w, p), v in tuning.items()}
    for split in claims:
        rows = fusion.rank(signals[split], *best)
        (PROCESSED / f"retrieved_{split}.json").write_text(json.dumps({c["id"]: r for c, r in zip(claims[split], rows)}))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "retrieval.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("dev_grid")}, indent=1))


if __name__ == "__main__":
    main()
