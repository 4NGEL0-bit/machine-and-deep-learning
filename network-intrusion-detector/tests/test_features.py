"""Tests for the feature contract."""

from __future__ import annotations

import pytest

from ids.features import CLASSES, FEATURE_NAMES, Connection


def test_vector_order_and_length() -> None:
    conn = Connection(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    assert conn.to_vector() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    assert len(FEATURE_NAMES) == 8


def test_five_classes() -> None:
    assert CLASSES == ("normal", "dos", "probe", "r2l", "u2r")


def test_from_mapping_requires_all() -> None:
    with pytest.raises(ValueError, match="missing features"):
        Connection.from_mapping({"duration": 0.1})


def test_range_validation() -> None:
    with pytest.raises(ValueError, match="out of range"):
        Connection(1.2, 0, 0, 0, 0, 0, 0, 0)
