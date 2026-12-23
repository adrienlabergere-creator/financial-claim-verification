"""Encode the evidence corpus once and store the vectors.

Usage: python -m src.encode_corpus
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.dense import DenseEncoder

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> None:
    """Write corpus_vectors.npy, in the order of corpus.jsonl."""
    corpus = [json.loads(line) for line in open(PROCESSED / "corpus.jsonl")]
    start = time.perf_counter()
    vectors = DenseEncoder().encode([f"{p['title']} {p['text']}" for p in corpus])
    np.save(PROCESSED / "corpus_vectors.npy", vectors.astype(np.float16))
    print(f"{len(vectors)} passages in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
