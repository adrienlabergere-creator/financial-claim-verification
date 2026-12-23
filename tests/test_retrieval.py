"""Unit tests for BM25 and the ranking metrics."""

import math

import pytest

from src.retrieval import BM25, recall_at_k, reciprocal_rank, tokenize


def test_tokenize_joins_thousands():
    assert tokenize("Aon's net income was $1,234.5") == ["aon", "net", "income", "1234.5"]


def test_bm25_score_matches_formula():
    index = BM25(["revenue rose", "debt fell"], k1=1.5, b=0.75)
    pid, score = index.search("revenue", 1)[0]
    assert pid == 0 and score == pytest.approx(math.log(1 + 1.5 / 1.5) * 2.5 / 2.5)


def test_unknown_query_returns_nothing():
    assert BM25(["revenue rose"]).search("zzz") == []


def test_metrics():
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 2) == 0.5
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
