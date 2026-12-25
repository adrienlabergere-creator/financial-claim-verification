"""Metrics and paired statistical tests used to compare verifiers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Mean of the F1 scores of the two classes."""
    scores = []
    for c in (0, 1):
        tp = np.sum((predictions == c) & (labels == c))
        denominator = np.sum(predictions == c) + np.sum(labels == c)
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on the claims where only one system is right."""
    a, b = int(np.sum(correct_a & ~correct_b)), int(np.sum(~correct_a & correct_b))
    p = binomtest(a, a + b).pvalue if a + b else 1.0
    return {"only_a": a, "only_b": b, "p": float(p)}


def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, groups: np.ndarray, n: int = 10_000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Accuracy gap a - b with its 95% interval, resampling groups (e.g. companies) of claims."""
    diff = correct_a.astype(float) - correct_b.astype(float)
    _, index = np.unique(groups, return_inverse=True)
    sums, sizes = np.bincount(index, diff), np.bincount(index)
    draws = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    gaps = sums[draws].sum(1) / sizes[draws].sum(1)
    low, high = np.percentile(gaps, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Holm correction for several comparisons."""
    order, out, running = np.argsort(p_values), [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimising the log-loss; to be fitted on dev."""
    def loss(log_t: float) -> float:
        return -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(labels)), labels].mean()
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 4), method="bounded").x))


def confidences(logits: np.ndarray, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Predicted labels and their probabilities."""
    p = softmax(logits / temperature, axis=1)
    return p.argmax(1), p.max(1)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Average gap between confidence and accuracy."""
    index = np.minimum(((confidence - 0.5) * 2 * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[index == b].mean() - correct[index == b].mean()) * np.mean(index == b)
                     for b in np.unique(index)))


def coverage_at_risk(confidence: np.ndarray, correct: np.ndarray, risk: float = 0.05) -> float:
    """Largest share of claims answered, most confident first, with an error rate within ``risk``."""
    errors = np.cumsum(~correct[np.argsort(-confidence, kind="stable")])
    allowed = np.nonzero(errors / np.arange(1, len(errors) + 1) <= risk)[0]
    return float((allowed[-1] + 1) / len(errors)) if len(allowed) else 0.0


def fit_reliability(confidence: np.ndarray, supported: np.ndarray, correct: np.ndarray) -> dict[str, list[float]]:
    """Logistic curve, for each verdict, from the probability of its calculations to the chance that it is right.

    The two verdicts need their own curve: a calculation that confirms a claim is rarely wrong, whatever
    its probability, while an unlikely calculation that contradicts it proves little.
    """
    curves = {}
    for name, chosen in (("supported", supported), ("refuted", ~supported)):
        x, y = confidence[chosen], correct[chosen]

        def loss(w: np.ndarray) -> float:
            z = w[0] + w[1] * x
            return float(np.mean(np.logaddexp(0, np.where(y, -z, z))) + 1e-3 * w[1] ** 2)
        curves[name] = [round(float(v), 4) for v in minimize(loss, np.zeros(2)).x]
    return curves


def reliability(confidence: np.ndarray, supported: np.ndarray, curves: dict[str, list[float]]) -> np.ndarray:
    """Estimated chance that each verdict is right."""
    a = np.where(supported, curves["supported"][0], curves["refuted"][0])
    b = np.where(supported, curves["supported"][1], curves["refuted"][1])
    return 1 / (1 + np.exp(-(a + b * confidence)))
