"""Explainability: why did the model score this alert the way it did?

For logistic regression the logit is a plain linear sum::

    z = intercept + Σ (coef_i · x_i)

so ``coef_i · x_i`` is feature *i*'s signed contribution to that score — exact,
not an approximation, so no SHAP machinery is needed for this linear model.
A positive contribution pushes the alert toward "incident".
"""

from __future__ import annotations

from dataclasses import dataclass

from .features import FEATURE_NAMES
from .model import TriageModel


@dataclass
class Contribution:
    """One feature's signed push on the decision."""

    feature: str
    value: float
    contribution: float  # signed: > 0 pushes toward "incident"


def explain(model: TriageModel, vector: list[float]) -> list[Contribution]:
    """Return per-feature contributions, largest absolute magnitude first."""
    coef = model.coef
    contributions = [
        Contribution(
            feature=FEATURE_NAMES[i],
            value=float(vector[i]),
            contribution=float(coef[i] * vector[i]),
        )
        for i in range(len(FEATURE_NAMES))
    ]
    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
    return contributions
