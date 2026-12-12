"""Explainability for a multiclass forest.

Two honest, non-fabricated signals accompany every prediction:

* the **probability distribution** across the five classes — the model's own
  per-connection output, so the confidence (and any ambiguity) is visible; and
* the **global feature importances** — which signals the forest relies on
  overall, useful for a hunter deciding what to pivot on.

No per-sample causal attribution is claimed (that would need SHAP / tree
interpretation); the probability vector is the per-connection truth.
"""

from __future__ import annotations

from dataclasses import dataclass

from .features import FEATURE_NAMES
from .model import IDSModel


@dataclass
class ClassProb:
    label: str
    probability: float


@dataclass
class FeatureImportance:
    feature: str
    importance: float


@dataclass
class Explanation:
    predicted: str
    probabilities: list[ClassProb]
    importances: list[FeatureImportance]


def explain(model: IDSModel, vector: list[float]) -> Explanation:
    proba = model.predict_proba([vector])[0]
    classes = model.classes
    probs = sorted(
        (ClassProb(classes[i], float(proba[i])) for i in range(len(classes))),
        key=lambda c: c.probability,
        reverse=True,
    )
    imp = model.importances
    importances = sorted(
        (FeatureImportance(FEATURE_NAMES[i], float(imp[i])) for i in range(len(FEATURE_NAMES))),
        key=lambda f: f.importance,
        reverse=True,
    )
    return Explanation(predicted=probs[0].label, probabilities=probs, importances=importances)
