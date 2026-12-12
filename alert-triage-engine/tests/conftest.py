"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from triage.model import TriageModel


@pytest.fixture
def trained_model() -> TriageModel:
    """A small, fast, deterministic model trained on synthetic data."""
    rng = np.random.default_rng(1)
    features: list[list[float]] = []
    labels: list[int] = []
    for _ in range(400):
        truth = 1 if rng.random() < 0.3 else 0

        def clamp(value: float) -> float:
            return float(min(1.0, max(0.0, value)))

        features.append(
            [
                clamp((0.7 if truth else 0.3) + (rng.random() - 0.5) * 0.3),
                float(rng.random()),
                clamp((0.6 if truth else 0.3) + (rng.random() - 0.5) * 0.3),
                1.0 if rng.random() < (0.5 if truth else 0.2) else 0.0,
                1.0 if rng.random() < (0.5 if truth else 0.05) else 0.0,
                clamp((0.6 if truth else 0.35) + (rng.random() - 0.5) * 0.3),
            ]
        )
        labels.append(truth)
    return TriageModel().fit(features, labels)
