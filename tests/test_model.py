"""Unit tests for the verifier inputs, the forward pass and the evaluation metrics."""

import random

import numpy as np
import pytest

from src.evaluation import (coverage_at_risk, expected_calibration_error, fit_temperature, holm, macro_f1, mcnemar,
                            paired_bootstrap)
from src.preprocessing import Example, select_passages

CLAIM = {"id": "x", "evidence": ["g1", "g2"]}


def test_training_passages_always_hold_the_gold_evidence():
    chosen = select_passages(CLAIM, "retrieved", {"x": ["a", "b", "g1", "c"]}, 3, True, random.Random(0))
    assert len(chosen) == 3 and {"g1", "g2"} <= set(chosen)


def test_evaluation_passages_never_get_gold_added():
    assert select_passages(CLAIM, "retrieved", {"x": ["a", "b", "g1"]}, 2, False, random.Random(0)) == ["a", "b"]


def test_metrics_on_known_values():
    y = np.array([0, 1, 1, 0])
    assert macro_f1(y, y) == 1.0
    assert mcnemar(np.array([True] * 6), np.array([False] * 6))["p"] == pytest.approx(2 / 64)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert coverage_at_risk(np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, True, False, True]), 0.05) == 0.5
    assert expected_calibration_error(np.array([1.0, 1.0]), np.array([True, False])) == pytest.approx(0.5)


def test_bootstrap_interval_contains_the_gap():
    gap, low, high = paired_bootstrap(np.array([True, True, False, True] * 20), np.array([True, False] * 40),
                                      np.repeat(np.arange(20), 4))
    assert low <= gap <= high


def test_temperature_softens_overconfident_logits():
    logits = np.array([[8.0, 0.0], [8.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    assert fit_temperature(logits, np.array([0, 0, 1, 1])) > 1


def test_encoder_forward_pass_and_gradient():
    torch = pytest.importorskip("torch")
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    from models.advanced import EncoderVerifier

    class Tokens(dict):
        def to(self, _):
            return self

    model = EncoderVerifier.__new__(EncoderVerifier)
    torch.nn.Module.__init__(model)
    model.model = ModernBertForSequenceClassification(ModernBertConfig(
        vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_labels=2,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2))
    model.max_length = 8
    model.tokenizer = lambda a, b, **_: Tokens(input_ids=torch.ones(len(a), 8, dtype=torch.long),
                                               attention_mask=torch.ones(len(a), 8, dtype=torch.long))
    logits = model([Example("1", "claim", "text", 1)] * 3)
    assert logits.shape == (3, 2)
    logits.sum().backward()
    assert any(p.grad is not None for p in model.parameters())


def test_number_search_finds_a_change_and_ignores_an_unreachable_number() -> None:
    """The blind baseline combines the numbers of the evidence, not the years."""
    from models.baseline import NumberSearch, numbers_in
    texts = ["(Acme 2012 annual report) revenue | 2011: 120 | 2010: 100"]
    assert numbers_in(texts[0]) == [120.0, 100.0]
    search = NumberSearch(passages=1)
    assert search.supports("In Acme's 2012 annual report, revenue grew by 20.0%.", texts)
    assert not search.supports("In Acme's 2012 annual report, revenue grew by 37.0%.", texts)
    assert not search.supports("In Acme's 2012 annual report, revenue grew by 20.0%.", [])


def test_model_size_helpers() -> None:
    """Frozen weights count in the size but are not saved."""
    import torch
    from models.utils import count_parameters, size_in_mb, trained_weights
    layer = torch.nn.Linear(10, 5)
    layer.bias.requires_grad = False
    assert count_parameters(layer) == 55 and count_parameters(layer, trainable_only=True) == 50
    assert size_in_mb(layer) == pytest.approx(55 * 4 / 1e6)
    assert list(trained_weights(layer)) == ["weight"]


def test_reliability_follows_the_success_rate_of_each_verdict() -> None:
    """Confirmed claims are always right here, refuted ones only when the calculation is likely."""
    from src.evaluation import fit_reliability, reliability
    p = np.tile([0.1, 0.9], 100)
    supported = np.repeat([True, False], 100)
    curves = fit_reliability(p, supported, supported | (p > 0.5))
    out = reliability(np.array([0.1, 0.1, 0.9]), np.array([True, False, False]), curves)
    assert out[0] > 0.9 and out[1] < 0.3 and out[2] > 0.7
