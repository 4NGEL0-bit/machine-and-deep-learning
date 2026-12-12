"""End-to-end classification: a raw connection in, a labelled verdict out."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .explain import Explanation, explain
from .features import Connection
from .model import IDSModel


@dataclass
class Verdict:
    predicted: str
    confidence: float
    explanation: Explanation

    @property
    def is_attack(self) -> bool:
        return self.predicted != "normal"


class IDSPipeline:
    """Compose features → forest → explanation into one call."""

    def __init__(self, model: IDSModel) -> None:
        self.model = model

    def classify(self, connection: Connection | Mapping[str, float]) -> Verdict:
        if not isinstance(connection, Connection):
            connection = Connection.from_mapping(connection)
        vector = connection.to_vector()
        exp = explain(self.model, vector)
        return Verdict(
            predicted=exp.predicted,
            confidence=exp.probabilities[0].probability,
            explanation=exp,
        )
