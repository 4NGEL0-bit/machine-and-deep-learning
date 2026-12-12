"""Tests for the classify pipeline."""

from __future__ import annotations

from phishdetect.features import CLASSES
from phishdetect.model import NaiveBayes
from phishdetect.pipeline import PhishPipeline


def test_classify(trained_model: NaiveBayes) -> None:
    pipe = PhishPipeline(trained_model)
    v = pipe.classify("paypal-verify-suspended.xyz/confirm")
    assert v.predicted in CLASSES
    assert 0.5 <= v.confidence <= 1.0
    assert isinstance(v.is_phish, bool)
    assert len(v.explanation.tokens) > 0
