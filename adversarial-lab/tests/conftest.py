"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from advlab.model import MLP
from advlab.shapes import gen_dataset


@pytest.fixture(scope="session")
def data() -> tuple[np.ndarray, np.ndarray]:
    return gen_dataset(1500, np.random.default_rng(0))


@pytest.fixture(scope="session")
def trained_model(data: tuple[np.ndarray, np.ndarray]) -> MLP:
    X, y = data
    return MLP(hidden=48).fit(X, y, epochs=20)
