"""Tests for the triage model."""

from __future__ import annotations

import numpy as np
import pytest

from triage.model import TriageModel


def test_predict_proba_in_unit_interval(trained_model: TriageModel) -> None:
    rows = [[0.5] * 6, [0.9, 0.9, 0.9, 1, 1, 0.9], [0.1, 0.1, 0.1, 0, 0, 0.1]]
    proba = trained_model.predict_proba(rows)
    assert proba.shape == (3,)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_high_risk_scores_above_low_risk(trained_model: TriageModel) -> None:
    high = trained_model.predict_proba([[0.9, 0.8, 0.9, 1, 1, 0.9]])[0]
    low = trained_model.predict_proba([[0.2, 0.3, 0.2, 0, 0, 0.2]])[0]
    assert high > low


def test_unfitted_model_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        TriageModel().predict_proba([[0.5] * 6])


def test_save_load_roundtrip(trained_model: TriageModel, tmp_path) -> None:
    path = tmp_path / "model.npz"
    trained_model.save(path)
    loaded = TriageModel.load(path)
    row = [[0.7, 0.6, 0.7, 1, 1, 0.6]]
    assert abs(loaded.predict_proba(row)[0] - trained_model.predict_proba(row)[0]) < 1e-9
