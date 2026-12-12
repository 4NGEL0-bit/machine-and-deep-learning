"""Tests for the explainability layer."""

from __future__ import annotations

from triage.explain import explain
from triage.features import FEATURE_NAMES
from triage.model import TriageModel


def test_explain_covers_every_feature(trained_model: TriageModel) -> None:
    contributions = explain(trained_model, [0.8, 0.5, 0.7, 1.0, 1.0, 0.6])
    assert len(contributions) == len(FEATURE_NAMES)
    assert {c.feature for c in contributions} == set(FEATURE_NAMES)


def test_explain_sorted_by_absolute_magnitude(trained_model: TriageModel) -> None:
    contributions = explain(trained_model, [0.8, 0.5, 0.7, 1.0, 1.0, 0.6])
    magnitudes = [abs(c.contribution) for c in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_zero_features_have_zero_contribution(trained_model: TriageModel) -> None:
    contributions = explain(trained_model, [0.0] * len(FEATURE_NAMES))
    assert all(abs(c.contribution) < 1e-9 for c in contributions)
