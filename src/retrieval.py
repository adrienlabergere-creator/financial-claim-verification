"""BM25 retrieval over report passages, written from scratch, and ranking metrics."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

STOP_WORDS = frozenset("a an and are as at be by for from in is it its of on or that the their this to was were "
                       "will with what which annual report".split())


def tokenize(text: str) -> list[str]:
    """Lower-case word and number tokens without stop words or possessives."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower()).replace("'s", "")
    return [t for t in re.findall(r"\d+(?:\.\d+)?|[a-z&*]+", text) if t not in STOP_WORDS]


class BM25:
    """Okapi BM25 stored as a sparse passage-by-term matrix."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        """Index the passages.

        Args:
            texts: passages to index.
            k1: term-frequency saturation.
            b: strength of the length normalisation.
        """
        self.vocabulary: dict[str, int] = {}
        rows, cols, tfs, lengths = [], [], [], []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                rows.append(i)
                cols.append(self.vocabulary.setdefault(term, len(self.vocabulary)))
                tfs.append(tf)
        n, row, col = len(texts), np.array(rows), np.array(cols)
        tf, length = np.array(tfs, float), np.array(lengths, float)
        df = np.bincount(col, minlength=len(self.vocabulary))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length[row] / length.mean())
        weights = idf[col] * tf * (k1 + 1) / (tf + norm)
        self.matrix = csr_matrix((weights, (row, col)), shape=(n, len(self.vocabulary))).tocsc()

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return the k best (passage index, score) pairs."""
        terms = sorted({self.vocabulary[t] for t in tokenize(query) if t in self.vocabulary})
        if not terms:
            return []
        scores = np.asarray(self.matrix[:, terms].sum(axis=1)).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        return [(int(i), float(scores[i])) for i in top]


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Share of gold passages found in the first k results."""
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def reciprocal_rank(ranked: list[str], gold: list[str]) -> float:
    """Inverse rank of the first gold passage (0 if absent)."""
    return next((1 / r for r, pid in enumerate(ranked, 1) if pid in set(gold)), 0.0)
