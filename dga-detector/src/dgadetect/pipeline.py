"""End-to-end classification: a domain string in, a labelled verdict out."""

from __future__ import annotations

from dataclasses import dataclass

from .explain import Explanation, explain
from .model import CharLSTM


@dataclass
class Verdict:
    domain: str
    predicted: str
    confidence: float  # confidence in the predicted class, in [0.5, 1]
    explanation: Explanation

    @property
    def is_dga(self) -> bool:
        return self.predicted == "dga"


class DGAPipeline:
    """Compose domain -> LSTM -> explanation into one verdict."""

    def __init__(self, model: CharLSTM) -> None:
        self.model = model

    def classify(self, domain: str) -> Verdict:
        exp = explain(self.model, domain)
        conf = exp.probability if exp.predicted == "dga" else 1.0 - exp.probability
        return Verdict(domain=domain, predicted=exp.predicted, confidence=conf, explanation=exp)
