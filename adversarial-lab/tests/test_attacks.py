"""Tests for the FGSM / PGD attacks."""

from __future__ import annotations

import numpy as np

from advlab.attacks import fgsm, pgd
from advlab.model import MLP
from advlab.shapes import gen_dataset


def test_fgsm_within_ball_and_range(trained_model: MLP) -> None:
    X, y = gen_dataset(20, np.random.default_rng(5))
    eps = 0.1
    adv = fgsm(trained_model, X, y, eps)
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert np.max(np.abs(adv - X)) <= eps + 1e-9


def test_pgd_within_ball_and_range(trained_model: MLP) -> None:
    X, y = gen_dataset(20, np.random.default_rng(6))
    eps = 0.1
    adv = pgd(trained_model, X, y, eps, steps=10)
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert np.max(np.abs(adv - X)) <= eps + 1e-6


def test_attacks_reduce_accuracy(trained_model: MLP) -> None:
    X, y = gen_dataset(300, np.random.default_rng(8))
    clean = (trained_model.predict(X) == y).mean()
    adv_acc = (trained_model.predict(fgsm(trained_model, X, y, 0.2)) == y).mean()
    assert clean > 0.9
    assert adv_acc < clean - 0.3  # the attack clearly breaks the model
