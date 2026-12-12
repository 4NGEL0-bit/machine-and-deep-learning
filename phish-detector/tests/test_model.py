"""Tests for the from-scratch Naive Bayes."""

from __future__ import annotations

import numpy as np
import pytest

from phishdetect.features import tokenize
from phishdetect.generate import gen_sample
from phishdetect.model import NaiveBayes


def test_proba_range_and_learns(trained_model: NaiveBayes) -> None:
    rng = np.random.default_rng(9)
    X, y = [], []
    for _ in range(600):
        url, label = gen_sample(rng)
        X.append(tokenize(url))
        y.append(label)
    p = trained_model.predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all()
    assert (trained_model.predict(X) == np.array(y)).mean() > 0.9


def test_token_deltas_align(trained_model: NaiveBayes) -> None:
    toks = tokenize("paypal-verify-suspended.xyz")
    deltas = trained_model.token_deltas(toks)
    assert [t for t, _ in deltas] == toks
    # a known phishy token should contribute positively
    assert trained_model.delta.get("suspended", 0.0) > 0


def test_save_requires_fit(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        NaiveBayes().save(tmp_path / "x.npz")


def test_save_load_roundtrip(trained_model: NaiveBayes, tmp_path) -> None:
    p = tmp_path / "m.npz"
    trained_model.save(p)
    loaded = NaiveBayes.load(p)
    toks = tokenize("secure-login.top/confirm")
    assert abs(loaded.proba_one(toks) - trained_model.proba_one(toks)) < 1e-9
