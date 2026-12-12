"""Tests for URL tokenization."""

from __future__ import annotations

from phishdetect.features import tokenize, valid_url


def test_strips_scheme_and_splits() -> None:
    toks = tokenize("https://www.example.com/login")
    assert "www" in toks and "example" in toks and "com" in toks and "login" in toks


def test_lexical_tokens() -> None:
    assert "__ip__" in tokenize("http://192.168.0.1/paypal")
    assert "__at__" in tokenize("http://safe.com@evil.xyz/login")
    assert "__subdomains__" in tokenize("a.b.c.d.example.xyz")


def test_valid_url() -> None:
    assert valid_url("example.com/x")
    assert not valid_url("nodot")
