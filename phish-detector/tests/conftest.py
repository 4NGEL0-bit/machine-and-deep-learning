"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from phishdetect.features import tokenize
from phishdetect.generate import gen_sample
from phishdetect.model import NaiveBayes


@pytest.fixture(scope="session")
def trained_model() -> NaiveBayes:
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(2000):
        url, label = gen_sample(rng)
        X.append(tokenize(url))
        y.append(label)
    return NaiveBayes().fit(X, y)
