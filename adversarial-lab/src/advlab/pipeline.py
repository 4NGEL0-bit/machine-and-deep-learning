"""Compose classify + attack into reported verdicts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .attacks import fgsm, pgd
from .explain import ClassProb, probabilities
from .model import MLP
from .shapes import CLASSES


@dataclass
class Verdict:
    predicted: str
    confidence: float
    probabilities: list[ClassProb]


@dataclass
class AttackResult:
    method: str
    epsilon: float
    original: Verdict
    adversarial: Verdict
    perturbation: list[float]  # adv - original image, flattened
    adv_image: list[float]
    fooled: bool  # prediction changed from the original


class AdversarialPipeline:
    def __init__(self, model: MLP) -> None:
        self.model = model

    def _verdict(self, image: NDArray[np.float64]) -> Verdict:
        p = self.model.predict_proba(image.reshape(1, -1))[0]
        probs = probabilities(p)
        return Verdict(
            predicted=probs[0].label, confidence=probs[0].probability, probabilities=probs
        )

    def classify(self, image: NDArray[np.float64]) -> Verdict:
        return self._verdict(np.asarray(image, dtype=float))

    def attack(
        self,
        image: NDArray[np.float64],
        epsilon: float,
        method: str = "fgsm",
        label: int | None = None,
    ) -> AttackResult:
        x = np.asarray(image, dtype=float).reshape(1, -1)
        orig = self._verdict(x[0])
        # untargeted: ascend the loss of the true label, or the model's own call if unknown
        y = np.array([label if label is not None else CLASSES.index(orig.predicted)])
        fn = pgd if method == "pgd" else fgsm
        adv = fn(self.model, x, y, epsilon)
        adv_v = self._verdict(adv[0])
        return AttackResult(
            method=method,
            epsilon=epsilon,
            original=orig,
            adversarial=adv_v,
            perturbation=(adv[0] - x[0]).tolist(),
            adv_image=adv[0].tolist(),
            fooled=adv_v.predicted != orig.predicted,
        )
