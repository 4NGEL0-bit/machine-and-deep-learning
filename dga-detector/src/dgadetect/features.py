"""The character vocabulary and the domain -> integer-sequence contract.

A domain name is classified from its characters alone, so the only feature
engineering is a fixed, deterministic character vocabulary. Index 0 is reserved
for padding / unknown characters so the mapping is stable across runs.
"""

from __future__ import annotations

from collections.abc import Sequence

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-."
STOI = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 is PAD/UNK
ITOS = {i + 1: c for i, c in enumerate(CHARS)}
VOCAB = len(CHARS) + 1
MAXLEN = 45
CLASSES = ("legit", "dga")


def normalise(domain: str) -> str:
    """Lower-case, strip a scheme/``www.`` prefix and any trailing slash path."""
    d = domain.strip().lower()
    for pre in ("http://", "https://"):
        if d.startswith(pre):
            d = d[len(pre) :]
    if d.startswith("www."):
        d = d[4:]
    d = d.split("/")[0]
    return d[:MAXLEN]


def encode(domain: str) -> list[int]:
    """Map a domain to a list of vocabulary indices (unknown chars -> 0)."""
    return [STOI.get(c, 0) for c in normalise(domain)]


def valid_domain(domain: str) -> bool:
    """A minimal structural check: non-empty after normalising, has a dot."""
    d = normalise(domain)
    return len(d) >= 3 and "." in d


def encode_batch(domains: Sequence[str]) -> list[list[int]]:
    return [encode(d) for d in domains]
