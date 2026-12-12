"""Turn a classification / attack into a reported result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .shapes import CLASSES


@dataclass
class ClassProb:
    label: str
    probability: float


def probabilities(p: NDArray[np.float64]) -> list[ClassProb]:
    """Sorted descending list of (class, probability)."""
    return sorted(
        (ClassProb(CLASSES[i], float(p[i])) for i in range(len(CLASSES))),
        key=lambda c: c.probability,
        reverse=True,
    )
