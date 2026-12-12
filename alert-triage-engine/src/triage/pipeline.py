"""End-to-end triage: a raw alert in, a decision with reasons out."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .explain import Contribution, explain
from .features import Alert
from .model import TriageModel

DEFAULT_THRESHOLD = 0.60


@dataclass
class TriageResult:
    score: float
    action: str  # "escalate" | "auto_close"
    threshold: float
    contributions: list[Contribution] = field(default_factory=list)

    @property
    def top_reason(self) -> str:
        if not self.contributions:
            return ""
        top = self.contributions[0]
        sign = "+" if top.contribution >= 0 else ""
        return f"{top.feature} ({sign}{top.contribution:.2f})"


class TriagePipeline:
    """Compose features → model → explanation into one call."""

    def __init__(self, model: TriageModel, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.model = model
        self.threshold = threshold

    def triage(self, alert: Alert | Mapping[str, float]) -> TriageResult:
        if not isinstance(alert, Alert):
            alert = Alert.from_mapping(alert)
        vector = alert.to_vector()
        score = float(self.model.predict_proba([vector])[0])
        action = "escalate" if score >= self.threshold else "auto_close"
        return TriageResult(
            score=score,
            action=action,
            threshold=self.threshold,
            contributions=explain(self.model, vector),
        )
