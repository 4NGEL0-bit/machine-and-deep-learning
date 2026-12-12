"""Tests for the random-forest detector."""

from __future__ import annotations

import numpy as np

from ids.features import CLASSES
from ids.model import IDSModel


def test_proba_rows_sum_to_one(trained_model: IDSModel) -> None:
    proba = trained_model.predict_proba([[0.5] * 8, [0.9, 0.1, 0.05, 0.9, 0.85, 0.8, 0.85, 0.85]])
    assert proba.shape == (2, len(CLASSES))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_dos_pattern_predicts_dos(trained_model: IDSModel) -> None:
    # high count / srv_count / serror_rate is the DoS signature
    pred = trained_model.predict([[0.05, 0.1, 0.05, 0.92, 0.88, 0.82, 0.85, 0.85]])[0]
    assert pred == "dos"


def test_unfitted_raises() -> None:
    import pytest

    with pytest.raises(RuntimeError, match="not fitted"):
        IDSModel().predict([[0.5] * 8])


def test_save_load_roundtrip(trained_model: IDSModel, tmp_path) -> None:
    path = tmp_path / "ids.npz"
    trained_model.save(path)
    loaded = IDSModel.load(path)
    row = [[0.1, 0.45, 0.4, 0.25, 0.3, 0.05, 0.75, 0.3]]
    assert loaded.predict(row)[0] == trained_model.predict(row)[0]
