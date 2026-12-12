"""Compose tokenize -> Naive Bayes -> explanation into one verdict."""

from __future__ import annotations

from dataclasses import dataclass

from .explain import Explanation, explain
from .model import NaiveBayes


@dataclass
class Verdict:
    url: str
    predicted: str
    confidence: float
    explanation: Explanation

    @property
    def is_phish(self) -> bool:
        return self.predicted == "phish"


class PhishPipeline:
    def __init__(self, model: NaiveBayes) -> None:
        self.model = model

    def classify(self, url: str) -> Verdict:
        exp = explain(self.model, url)
        conf = exp.probability if exp.predicted == "phish" else 1.0 - exp.probability
        return Verdict(url=url, predicted=exp.predicted, confidence=conf, explanation=exp)
