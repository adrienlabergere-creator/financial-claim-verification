"""Claim-only baseline: guesses from the wording and the number, without any evidence."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def claim_only_classifier(c: float = 1.0) -> Pipeline:
    """TF-IDF on words and characters followed by a logistic regression."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True))])
    return Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=3000, C=c))])
