"""Tests for the from-scratch char-LSTM, including a numerical gradient check."""

from __future__ import annotations

import numpy as np
import pytest

from dgadetect.features import encode
from dgadetect.generate import gen_sample
from dgadetect.model import CharLSTM


def test_gradients_match_numerical() -> None:
    """The hand-written BPTT must agree with finite differences (rel err < 1e-4)."""
    m = CharLSTM(hidden=8, emb=6, seed=1)
    idxs = encode("x7k-9qz.com")
    y = 1.0
    _, g = m._loss_grad(idxs, y)
    eps, worst = 1e-5, 0.0
    rng = np.random.default_rng(3)
    for name, P in m._params().items():
        flat = P.ravel()
        for k in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            orig = flat[k]
            flat[k] = orig + eps
            lp, _ = m._loss_grad(idxs, y)
            flat[k] = orig - eps
            lm, _ = m._loss_grad(idxs, y)
            flat[k] = orig
            num = (lp - lm) / (2 * eps)
            ana = g[name].ravel()[k]
            worst = max(worst, abs(num - ana) / max(1e-9, abs(num) + abs(ana)))
    assert worst < 1e-4


def test_proba_range(trained_model: CharLSTM) -> None:
    p = trained_model.predict_proba([encode("google.com"), encode("x9z4qkpt.biz")])
    assert p.shape == (2,)
    assert ((p >= 0) & (p <= 1)).all()


def test_learns(trained_model: CharLSTM) -> None:
    # Smoke test on the entropy-based families + legit (the dictionary-DGA family
    # is a known-hard case covered separately in the model card, not here).
    rng = np.random.default_rng(99)
    X, y = [], []
    while len(X) < 300:
        d, lab, fam = gen_sample(rng)
        if fam == "dict":
            continue
        X.append(encode(d))
        y.append(lab)
    acc = (trained_model.predict(X) == np.array(y)).mean()
    assert acc > 0.8


def test_trajectory_length(trained_model: CharLSTM) -> None:
    idxs = encode("malware.net")
    assert len(trained_model.trajectory(idxs)) == len(idxs)


def test_save_requires_fit(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        CharLSTM().save(tmp_path / "x.npz")


def test_save_load_roundtrip(trained_model: CharLSTM, tmp_path) -> None:
    p = tmp_path / "m.npz"
    trained_model.save(p)
    loaded = CharLSTM.load(p)
    a = trained_model.predict_proba([encode("abcd.com")])
    b = loaded.predict_proba([encode("abcd.com")])
    assert np.allclose(a, b)
