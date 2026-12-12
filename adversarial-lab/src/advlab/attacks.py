"""Evasion attacks — small input perturbations that flip the model's prediction.

Both are *untargeted*: they ascend the loss of the true (or assumed) class, driving
the model off the correct answer. They rely only on ``model.input_grad``.

- FGSM (Fast Gradient Sign Method): one step of size ``eps`` along the sign of the
  input gradient — the classic single-shot attack.
- PGD (Projected Gradient Descent): iterate small signed steps, projecting back into
  the L-infinity ball of radius ``eps`` and the valid [0, 1] pixel range each step.
  Strictly stronger than FGSM.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .model import MLP


def fgsm(
    model: MLP, X: NDArray[np.float64], y: NDArray[np.int_], eps: float
) -> NDArray[np.float64]:
    grad = model.input_grad(X, y)
    return np.clip(X + eps * np.sign(grad), 0.0, 1.0)


def pgd(
    model: MLP,
    X: NDArray[np.float64],
    y: NDArray[np.int_],
    eps: float,
    alpha: float | None = None,
    steps: int = 10,
    seed: int = 0,
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    a = alpha if alpha is not None else eps / 4
    adv = np.clip(X + rng.uniform(-eps, eps, X.shape), 0.0, 1.0)
    for _ in range(steps):
        adv = adv + a * np.sign(model.input_grad(adv, y))
        adv = np.clip(np.clip(adv, X - eps, X + eps), 0.0, 1.0)  # project to L-inf ball ∩ [0,1]
    return adv
