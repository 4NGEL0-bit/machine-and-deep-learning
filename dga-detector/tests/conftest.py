"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from dgadetect.features import encode
from dgadetect.generate import gen_sample
from dgadetect.model import CharLSTM


@pytest.fixture(scope="session")
def dataset() -> tuple[list[list[int]], np.ndarray]:
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(1200):
        dom, label, _ = gen_sample(rng)
        X.append(encode(dom))
        y.append(label)
    return X, np.array(y)


@pytest.fixture(scope="session")
def trained_model(dataset: tuple[list[list[int]], np.ndarray]) -> CharLSTM:
    X, y = dataset
    return CharLSTM(hidden=32, emb=16).fit(X, y, epochs=10)
