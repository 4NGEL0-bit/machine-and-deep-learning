"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from ids.model import IDSModel

# Per-class means mirror scripts/generate_data.py (kept small & fast for tests).
_MEANS = {
    "normal": [0.15, 0.45, 0.40, 0.25, 0.30, 0.05, 0.75, 0.30],
    "dos": [0.05, 0.10, 0.05, 0.90, 0.85, 0.80, 0.85, 0.85],
    "probe": [0.10, 0.15, 0.10, 0.45, 0.55, 0.25, 0.20, 0.85],
    "r2l": [0.35, 0.70, 0.30, 0.15, 0.20, 0.10, 0.60, 0.25],
    "u2r": [0.70, 0.80, 0.55, 0.10, 0.15, 0.08, 0.50, 0.20],
}


@pytest.fixture
def trained_model() -> IDSModel:
    rng = np.random.default_rng(0)
    features: list[list[float]] = []
    labels: list[str] = []
    for label, mean in _MEANS.items():
        for _ in range(120):
            row = [min(1.0, max(0.0, m + float(rng.normal(0, 0.12)))) for m in mean]
            features.append(row)
            labels.append(label)
    return IDSModel(n_estimators=60).fit(features, labels)
