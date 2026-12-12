"""Tests for feature extraction and validation."""

from __future__ import annotations

import pytest

from triage.features import FEATURE_NAMES, Alert


def test_to_vector_preserves_canonical_order() -> None:
    alert = Alert(0.1, 0.2, 0.3, 0.0, 1.0, 0.5)
    assert alert.to_vector() == [0.1, 0.2, 0.3, 0.0, 1.0, 0.5]
    assert len(alert.to_vector()) == len(FEATURE_NAMES)


def test_from_mapping_roundtrip() -> None:
    data = {name: 0.5 for name in FEATURE_NAMES}
    alert = Alert.from_mapping(data)
    assert alert.to_vector() == [0.5] * len(FEATURE_NAMES)


def test_from_mapping_rejects_missing_features() -> None:
    with pytest.raises(ValueError, match="missing features"):
        Alert.from_mapping({"severity": 0.5})


def test_out_of_range_value_rejected() -> None:
    with pytest.raises(ValueError, match="out of range"):
        Alert(1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
