"""A from-scratch MLP (one hidden ReLU layer, softmax) on NumPy.

Besides the usual parameter gradients, it exposes ``input_grad`` — the gradient of
the loss with respect to the *input* image. That is the quantity evasion attacks
need, and it is numerically gradient-checked in the test suite.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .shapes import C, N

if TYPE_CHECKING:
    from collections.abc import Callable


def _softmax(z: NDArray[np.float64]) -> NDArray[np.float64]:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(1, keepdims=True), dtype=np.float64)


class MLP:
    """input(400) -> hidden(ReLU) -> softmax(5)."""

    def __init__(self, hidden: int = 64, seed: int = 0) -> None:
        r = np.random.default_rng(seed)
        self.H = hidden
        self.W1 = r.normal(0, np.sqrt(2 / N), (N, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, np.sqrt(2 / hidden), (hidden, C))
        self.b2 = np.zeros(C)
        self.fitted = False

    def _forward(self, X: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        p = _softmax(a1 @ self.W2 + self.b2)
        return z1, a1, p

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._forward(X)[2]

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int_]:
        return np.asarray(self.predict_proba(X).argmax(1), dtype=np.int_)

    def loss_grads(
        self, X: NDArray[np.float64], y: NDArray[np.int_]
    ) -> tuple[float, tuple[NDArray[np.float64], ...]]:
        n = len(X)
        z1, a1, p = self._forward(X)
        Y = np.zeros((n, C))
        Y[np.arange(n), y] = 1
        loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean())
        dz2 = (p - Y) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(0)
        return loss, (dW1, db1, dW2, db2)

    def input_grad(self, X: NDArray[np.float64], y: NDArray[np.int_]) -> NDArray[np.float64]:
        """Gradient of the loss w.r.t. the input image (what FGSM/PGD ascend)."""
        n = len(X)
        z1, a1, p = self._forward(X)
        Y = np.zeros((n, C))
        Y[np.arange(n), y] = 1
        dz2 = (p - Y) / n
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        return dz1 @ self.W1.T

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int_],
        epochs: int = 30,
        lr: float = 0.2,
        batch: int = 64,
        seed: int = 1,
        adv_eps: float = 0.0,
        attack: Callable[[MLP, NDArray[np.float64], NDArray[np.int_], float], NDArray[np.float64]]
        | None = None,
    ) -> MLP:
        """Train. If ``adv_eps > 0`` each batch is perturbed with ``attack`` (adv. training)."""
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                bi = order[s : s + batch]
                xb, yb = X[bi], y[bi]
                if adv_eps > 0 and attack is not None:
                    xb = attack(self, xb, yb, adv_eps)
                _, (dW1, db1, dW2, db2) = self.loss_grads(xb, yb)
                self.W1 -= lr * dW1
                self.b1 -= lr * db1
                self.W2 -= lr * dW2
                self.b2 -= lr * db2
        self.fitted = True
        return self

    def save(self, path: str | Path) -> None:
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        np.savez(
            Path(path), W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, meta=np.array([self.H])
        )

    @classmethod
    def load(cls, path: str | Path) -> MLP:
        d = np.load(Path(path))
        m = cls(hidden=int(d["meta"][0]))
        m.W1, m.b1, m.W2, m.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        m.fitted = True
        return m

    def weights(self) -> dict[str, object]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "H": self.H,
        }
