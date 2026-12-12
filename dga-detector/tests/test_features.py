"""Tests for the domain -> sequence contract."""

from __future__ import annotations

from dgadetect.features import MAXLEN, encode, normalise, valid_domain


def test_normalise_strips_scheme_and_www() -> None:
    assert normalise("https://www.Example.com/path") == "example.com"


def test_encode_maps_unknown_to_zero() -> None:
    # space and non-ascii are not in the vocab -> 0
    assert encode("a b")[1] == 0
    assert all(v >= 0 for v in encode("café.com"))


def test_maxlen_truncation() -> None:
    long = "a" * 80 + ".com"
    assert len(normalise(long)) == MAXLEN


def test_valid_domain() -> None:
    assert valid_domain("good.com")
    assert not valid_domain("")
    assert not valid_domain("nodot")
