"""Multinomial Naive Bayes, written from scratch on NumPy.

Training counts how often each token appears in legit vs phishing URLs and turns
those counts into additive log-evidence (Laplace-smoothed). What matters for a
verdict is, per token, the *log-odds* it contributes:

    delta(t) = log P(t | phish) - log P(t | legit)

A URL's total log-odds is ``bias + sum(delta(t))``; the posterior P(phish) is the
sigmoid of that. Because every token contributes an independent, signed amount, the
model is fully interpretable — the demo shows each token's delta directly.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class NaiveBayes:
    def __init__(self) -> None:
        self.bias = 0.0  # log prior-odds  log(P(phish)/P(legit))
        self.default_delta = 0.0  # delta for a token unseen in training
        self.delta: dict[str, float] = {}
        self.fitted = False

    def fit(self, X: Sequence[Sequence[str]], y: Sequence[int]) -> NaiveBayes:
        counts: dict[int, dict[str, int]] = {0: defaultdict(int), 1: defaultdict(int)}
        total = {0: 0, 1: 0}
        docs = {0: 0, 1: 0}
        vocab: set[str] = set()
        for toks, lab in zip(X, y, strict=True):
            docs[lab] += 1
            for t in toks:
                counts[lab][t] += 1
                total[lab] += 1
                vocab.add(t)
        v = len(vocab)
        n = docs[0] + docs[1]
        self.bias = math.log(docs[1] / n) - math.log(docs[0] / n)

        def logp(c: int, token_count: int) -> float:
            return math.log((token_count + 1) / (total[c] + v))

        self.delta = {t: logp(1, counts[1][t]) - logp(0, counts[0][t]) for t in vocab}
        self.default_delta = logp(1, 0) - logp(0, 0)
        self.fitted = True
        return self

    def log_odds(self, toks: Sequence[str]) -> float:
        return self.bias + sum(self.delta.get(t, self.default_delta) for t in toks)

    def proba_one(self, toks: Sequence[str]) -> float:
        return 1.0 / (1.0 + math.exp(-self.log_odds(toks)))

    def predict_proba(self, X: Sequence[Sequence[str]]) -> np.ndarray:
        return np.array([self.proba_one(t) for t in X])

    def predict(self, X: Sequence[Sequence[str]]) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def token_deltas(self, toks: Sequence[str]) -> list[tuple[str, float]]:
        """Each token with its signed log-odds contribution (phish positive)."""
        return [(t, self.delta.get(t, self.default_delta)) for t in toks]

    # ---- persistence ----
    def save(self, path: str | Path) -> None:
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        tokens = np.array(list(self.delta.keys()))
        deltas = np.array(list(self.delta.values()), dtype=float)
        np.savez(
            Path(path), tokens=tokens, deltas=deltas, meta=np.array([self.bias, self.default_delta])
        )

    @classmethod
    def load(cls, path: str | Path) -> NaiveBayes:
        d = np.load(Path(path), allow_pickle=False)
        m = cls()
        m.bias, m.default_delta = (float(v) for v in d["meta"])
        m.delta = dict(zip(d["tokens"].tolist(), d["deltas"].tolist(), strict=True))
        m.fitted = True
        return m

    def weights(self) -> dict[str, object]:
        """Export for the browser demo to score + explain URLs identically."""
        return {"bias": self.bias, "default_delta": self.default_delta, "delta": self.delta}
