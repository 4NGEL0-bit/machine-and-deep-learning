"""Tests for the end-to-end pipeline."""

from __future__ import annotations

from ids.features import CLASSES, FEATURE_NAMES
from ids.model import IDSModel
from ids.pipeline import IDSPipeline


def test_classify_returns_valid_verdict(trained_model: IDSModel) -> None:
    pipe = IDSPipeline(trained_model)
    verdict = pipe.classify(
        {
            "duration": 0.1,
            "src_bytes": 0.45,
            "dst_bytes": 0.4,
            "count": 0.25,
            "srv_count": 0.3,
            "serror_rate": 0.05,
            "same_srv_rate": 0.75,
            "dst_host_count": 0.3,
        }
    )
    assert verdict.predicted in CLASSES
    assert 0.0 <= verdict.confidence <= 1.0
    assert len(verdict.explanation.probabilities) == len(CLASSES)
    assert len(verdict.explanation.importances) == len(FEATURE_NAMES)


def test_is_attack_flag(trained_model: IDSModel) -> None:
    pipe = IDSPipeline(trained_model)
    dos = pipe.classify(
        {
            "duration": 0.05,
            "src_bytes": 0.1,
            "dst_bytes": 0.05,
            "count": 0.92,
            "srv_count": 0.88,
            "serror_rate": 0.82,
            "same_srv_rate": 0.85,
            "dst_host_count": 0.85,
        }
    )
    assert dos.is_attack is True
