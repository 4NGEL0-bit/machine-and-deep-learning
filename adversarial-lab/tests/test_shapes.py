"""Tests for the synthetic shape generator."""

from __future__ import annotations

import numpy as np

from advlab.shapes import C, N, gen_dataset, gen_image


def test_image_shape_and_range() -> None:
    img = gen_image(0, np.random.default_rng(0))
    assert img.shape == (N,)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_dataset_labels_in_range() -> None:
    X, y = gen_dataset(50, np.random.default_rng(1))
    assert X.shape == (50, N)
    assert set(np.unique(y)).issubset(set(range(C)))
