"""Turn a scored URL into per-token evidence."""

from __future__ import annotations

from dataclasses import dataclass

from .features import CLASSES, tokenize
from .model import NaiveBayes


@dataclass
class TokenScore:
    token: str
    contribution: float  # signed log-odds toward phishing (positive = phishy)


@dataclass
class Explanation:
    predicted: str
    probability: float  # P(phish)
    tokens: list[TokenScore]


def explain(model: NaiveBayes, url: str) -> Explanation:
    toks = tokenize(url)
    p = model.proba_one(toks)
    predicted = CLASSES[1] if p >= 0.5 else CLASSES[0]
    tokens = [TokenScore(token=t, contribution=d) for t, d in model.token_deltas(toks)]
    return Explanation(predicted=predicted, probability=p, tokens=tokens)
