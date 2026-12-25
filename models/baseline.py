"""Two baselines without a language model: one ignores the evidence, the other ignores the wording."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.calculator import claimed_number


def claim_only_classifier(c: float = 1.0) -> Pipeline:
    """Guess from the claim alone: TF-IDF on words and characters followed by a logistic regression."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True))])
    return Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=3000, C=c))])


class NumberSearch:
    """Try simple calculations on the numbers of the evidence, without any understanding of the claim.

    A claim is supported when one of the usual formulas, applied to two numbers of the first ``passages``
    passages, gives the claimed number.
    """

    def __init__(self, passages: int = 3, same_passage: bool = True) -> None:
        self.passages, self.same_passage = passages, same_passage

    def groups(self, texts: list[str]) -> list[np.ndarray]:
        """Numbers that may be combined with each other."""
        found = [np.array(numbers_in(text)) for text in texts[:self.passages]]
        return found if self.same_passage else [np.concatenate(found)] if found else []

    def supports(self, claim: str, texts: list[str]) -> bool:
        """Whether some calculation gives the claimed number, whatever its sign."""
        shown = claimed_number(claim)
        digits = shown.strip("%").replace(",", "")
        target, percent = abs(float(digits)), shown.endswith("%")
        tolerance = 0.51 * 10 ** -(len(digits.split(".")[1]) if "." in digits else 0)
        for values in self.groups(texts):
            a, b = values[:, None], values[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                results = [100 * a / b, 100 * (a - b) / b] if percent else [a - b, a / b, (a + b) / 2]
            if any(np.any(np.abs(np.abs(r) - target) <= tolerance) for r in results):
                return True
        return False


def numbers_in(text: str) -> list[float]:
    """Numbers of a passage, without its title and without years."""
    body = re.sub(r"^\([^)]*\) ", "", text)
    values = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", body)]
    return [v for v in values if v and not (v.is_integer() and 1990 <= v <= 2030)]
