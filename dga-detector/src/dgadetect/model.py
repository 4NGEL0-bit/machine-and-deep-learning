"""A character-level LSTM written from scratch on NumPy.

Forward pass and backprop-through-time are implemented directly (no deep-learning
framework). The backward pass is numerically gradient-checked in the test suite.

Architecture: embedding -> single LSTM layer -> dense -> sigmoid (binary).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .features import MAXLEN, VOCAB


def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-x))


class CharLSTM:
    """Binary char-level LSTM: P(domain is DGA)."""

    def __init__(self, hidden: int = 48, emb: int = 16, seed: int = 0) -> None:
        r = np.random.default_rng(seed)
        self.H, self.D = hidden, emb
        k = 1.0 / np.sqrt(hidden)
        self.E = r.normal(0, 0.1, (VOCAB, emb))
        self.Wx = r.uniform(-k, k, (4 * hidden, emb))
        self.Wh = r.uniform(-k, k, (4 * hidden, hidden))
        self.b = np.zeros(4 * hidden)
        # forget-gate bias = 1 helps the LSTM retain early context
        self.b[hidden : 2 * hidden] = 1.0
        self.Wy = r.uniform(-k, k, (1, hidden))
        self.by = np.zeros(1)
        self.fitted = False

    def _params(self) -> dict[str, NDArray[np.float64]]:
        return {
            "E": self.E,
            "Wx": self.Wx,
            "Wh": self.Wh,
            "b": self.b,
            "Wy": self.Wy,
            "by": self.by,
        }

    # ---- forward (with per-step cache for backprop) ----
    def _forward_train(self, idxs: Sequence[int]) -> tuple[float, NDArray[np.float64], list[Any]]:
        h = np.zeros(self.H)
        c = np.zeros(self.H)
        steps = []
        for t in idxs:
            x = self.E[t]
            z = self.Wx @ x + self.Wh @ h + self.b
            i = _sigmoid(z[: self.H])
            f = _sigmoid(z[self.H : 2 * self.H])
            o = _sigmoid(z[2 * self.H : 3 * self.H])
            g = np.tanh(z[3 * self.H :])
            c_prev = c
            h_prev = h
            c = f * c + i * g
            h = o * np.tanh(c)
            steps.append((t, x, h_prev, c_prev, i, f, o, g, c.copy(), h.copy()))
        logit = float((self.Wy @ h + self.by)[0])
        return logit, h, steps

    def _loss_grad(
        self, idxs: Sequence[int], y: float
    ) -> tuple[float, dict[str, NDArray[np.float64]]]:
        """BCE loss and analytic gradients for one sequence (gradient-checked)."""
        if len(idxs) == 0:
            idxs = [0]
        logit, hT, steps = self._forward_train(idxs)
        p = _sigmoid(np.array([logit]))[0]
        eps = 1e-12
        loss = float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        grads = {k: np.zeros_like(v) for k, v in self._params().items()}
        dlogit = p - y
        grads["Wy"] += dlogit * hT.reshape(1, -1)
        grads["by"] += dlogit
        dh = self.Wy[0] * dlogit
        dc = np.zeros(self.H)
        for t, x, h_prev, c_prev, i, f, o, g, c_new, _h_new in reversed(steps):
            tanh_c = np.tanh(c_new)
            do = dh * tanh_c
            dc = dc + dh * o * (1 - tanh_c**2)
            di = dc * g
            dg = dc * i
            df = dc * c_prev
            dc_prev = dc * f
            dz = np.concatenate(
                [di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g**2)]
            )
            grads["b"] += dz
            grads["Wx"] += np.outer(dz, x)
            grads["Wh"] += np.outer(dz, h_prev)
            grads["E"][t] += self.Wx.T @ dz
            dh = self.Wh.T @ dz
            dc = dc_prev
        return loss, grads

    # ---- API ----
    def fit(
        self,
        X: Sequence[Sequence[int]],
        y: Sequence[int],
        epochs: int = 14,
        lr: float = 0.5,
        batch: int = 32,
        clip: float = 5.0,
        seed: int = 0,
    ) -> CharLSTM:
        rng = np.random.default_rng(seed)
        n = len(X)
        for ep in range(epochs):
            order = rng.permutation(n)
            cur = lr * (0.85**ep)  # simple decay for stable convergence
            for s in range(0, n, batch):
                bidx = order[s : s + batch]
                acc = {k: np.zeros_like(v) for k, v in self._params().items()}
                for j in bidx:
                    _, g = self._loss_grad(X[j], float(y[j]))
                    for k in acc:
                        acc[k] += g[k]
                norm = np.sqrt(sum(float((acc[k] ** 2).sum()) for k in acc))
                scale = (clip / norm) if norm > clip else 1.0
                m = len(bidx)
                for k, P in self._params().items():
                    P -= cur * scale * acc[k] / m
        self.fitted = True
        return self

    def proba_one(self, idxs: Sequence[int]) -> float:
        logit, _, _ = self._forward_train(idxs if len(idxs) else [0])
        return float(_sigmoid(np.array([logit]))[0])

    def predict_proba(self, X: Sequence[Sequence[int]]) -> NDArray[np.float64]:
        return np.array([self.proba_one(x) for x in X])

    def predict(self, X: Sequence[Sequence[int]]) -> NDArray[np.int_]:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def trajectory(self, idxs: Sequence[int]) -> list[float]:
        """Running P(DGA) after each character — the per-char suspicion curve."""
        h = np.zeros(self.H)
        c = np.zeros(self.H)
        out = []
        for t in idxs:
            x = self.E[t]
            z = self.Wx @ x + self.Wh @ h + self.b
            i = _sigmoid(z[: self.H])
            f = _sigmoid(z[self.H : 2 * self.H])
            o = _sigmoid(z[2 * self.H : 3 * self.H])
            g = np.tanh(z[3 * self.H :])
            c = f * c + i * g
            h = o * np.tanh(c)
            out.append(float(_sigmoid(self.Wy @ h + self.by)[0]))
        return out

    # ---- persistence ----
    def save(self, path: str | Path) -> None:
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        np.savez(
            Path(path),
            E=self.E,
            Wx=self.Wx,
            Wh=self.Wh,
            b=self.b,
            Wy=self.Wy,
            by=self.by,
            meta=np.array([self.H, self.D]),
        )

    @classmethod
    def load(cls, path: str | Path) -> CharLSTM:
        d = np.load(Path(path))
        h, emb = (int(v) for v in d["meta"])
        m = cls(hidden=h, emb=emb)
        m.E, m.Wx, m.Wh, m.b, m.Wy, m.by = d["E"], d["Wx"], d["Wh"], d["b"], d["Wy"], d["by"]
        m.fitted = True
        return m

    def weights(self) -> dict[str, Any]:
        """Export weights + vocab for the browser demo to run the same forward pass."""
        from .features import STOI

        return {
            "E": self.E.tolist(),
            "Wx": self.Wx.tolist(),
            "Wh": self.Wh.tolist(),
            "b": self.b.tolist(),
            "Wy": self.Wy.tolist(),
            "by": self.by.tolist(),
            "H": self.H,
            "D": self.D,
            "stoi": STOI,
            "maxlen": MAXLEN,
        }
