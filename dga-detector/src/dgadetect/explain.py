"""Turn a forward pass into human-readable evidence.

The key explanation for a sequence model is *where* suspicion accrued: the running
probability after each character. A sharp rise on a run of high-entropy characters
is the model's visible reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass

from .features import CLASSES, encode, normalise
from .model import CharLSTM


@dataclass
class CharScore:
    char: str
    score: float  # running P(DGA) after reading this character


@dataclass
class Explanation:
    predicted: str
    probability: float  # final P(DGA)
    trajectory: list[CharScore]


def explain(model: CharLSTM, domain: str) -> Explanation:
    text = normalise(domain)
    idxs = encode(domain)
    traj = model.trajectory(idxs)
    p = traj[-1] if traj else model.proba_one(idxs)
    predicted = CLASSES[1] if p >= 0.5 else CLASSES[0]
    chars = [CharScore(char=ch, score=s) for ch, s in zip(text, traj, strict=False)]
    return Explanation(predicted=predicted, probability=p, trajectory=chars)
