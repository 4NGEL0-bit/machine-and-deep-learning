"""Tests for the end-to-end pipeline."""

from __future__ import annotations

from dgadetect.features import CLASSES
from dgadetect.model import CharLSTM
from dgadetect.pipeline import DGAPipeline


def test_classify_verdict(trained_model: CharLSTM) -> None:
    pipe = DGAPipeline(trained_model)
    v = pipe.classify("kq7z9x2w4p.info")
    assert v.predicted in CLASSES
    assert 0.5 <= v.confidence <= 1.0
    assert isinstance(v.is_dga, bool)
    assert len(v.explanation.trajectory) > 0
    assert v.explanation.trajectory[-1].char != ""
