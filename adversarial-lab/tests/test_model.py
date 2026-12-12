"""Tests for the MLP, including a numerical check of the INPUT gradient."""

from __future__ import annotations

import numpy as np
import pytest

from advlab.model import MLP
from advlab.shapes import gen_dataset


def test_input_gradient_matches_numerical() -> None:
    """The input gradient (what attacks use) must match finite differences."""
    m = MLP(hidden=12, seed=2)
    X, y = gen_dataset(3, np.random.default_rng(1))
    g = m.input_grad(X, y)
    eps, worst = 1e-5, 0.0
    rng = np.random.default_rng(3)
    for i in range(len(X)):
        for j in rng.choice(X.shape[1], 10, replace=False):
            xp, xm = X.copy(), X.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            lp, _ = m.loss_grads(xp, y)
            lm, _ = m.loss_grads(xm, y)
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[i, j]) / max(1e-9, abs(num) + abs(g[i, j])))
    assert worst < 1e-4


def test_proba_shape_and_sum(trained_model: MLP) -> None:
    X, _ = gen_dataset(5, np.random.default_rng(7))
    p = trained_model.predict_proba(X)
    assert p.shape == (5, 5)
    assert np.allclose(p.sum(1), 1.0)


def test_learns(trained_model: MLP) -> None:
    X, y = gen_dataset(400, np.random.default_rng(9))
    assert (trained_model.predict(X) == y).mean() > 0.9


def test_save_requires_fit(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        MLP().save(tmp_path / "x.npz")


def test_save_load_roundtrip(trained_model: MLP, tmp_path) -> None:
    p = tmp_path / "m.npz"
    trained_model.save(p)
    loaded = MLP.load(p)
    X, _ = gen_dataset(4, np.random.default_rng(2))
    assert np.allclose(trained_model.predict_proba(X), loaded.predict_proba(X))
