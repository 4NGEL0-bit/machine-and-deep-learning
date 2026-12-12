"""Tests for the classify + attack pipeline."""

from __future__ import annotations

import numpy as np

from advlab.model import MLP
from advlab.pipeline import AdversarialPipeline
from advlab.shapes import CLASSES, N, gen_image


def test_classify(trained_model: MLP) -> None:
    pipe = AdversarialPipeline(trained_model)
    v = pipe.classify(gen_image(1, np.random.default_rng(0)))
    assert v.predicted in CLASSES
    assert 0.0 <= v.confidence <= 1.0
    assert len(v.probabilities) == len(CLASSES)


def test_attack_result_shapes(trained_model: MLP) -> None:
    pipe = AdversarialPipeline(trained_model)
    r = pipe.attack(gen_image(0, np.random.default_rng(1)), epsilon=0.2, method="fgsm")
    assert len(r.perturbation) == N
    assert len(r.adv_image) == N
    assert isinstance(r.fooled, bool)
    assert min(r.adv_image) >= 0.0 and max(r.adv_image) <= 1.0
