"""The triage model: a class-weighted logistic regression.

Logistic regression is a deliberate choice, not a placeholder: it is calibrated,
fast, and every coefficient is an explanation (see :mod:`triage.explain`).
``class_weight="balanced"`` compensates for the heavy benign/incident imbalance
a real alert stream carries, so rare true incidents are not drowned out.

The fitted model is persisted as a plain NumPy ``.npz`` array dump — the
coefficient vector, the intercept and the class labels — and inference runs in
pure NumPy. Loading a model therefore never executes code, unlike a
``joblib``/``pickle`` artifact, which deserialises arbitrary Python on load and
is a well-known remote-code-execution vector when the file is not fully trusted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

_UNFITTED = "model is not fitted; call fit() or load() first"


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic function."""
    out: NDArray[np.float64] = np.where(
        z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z))
    )
    return out


class TriageModel:
    """Class-weighted logistic regression with pickle-free persistence.

    Training uses scikit-learn; only the fitted weights are kept, so scoring
    (:meth:`predict_proba`) is pure NumPy and :meth:`save`/:meth:`load` round-trip
    through ``.npz`` without ever touching pickle.
    """

    def __init__(self) -> None:
        self._coef: NDArray[np.float64] | None = None
        self._intercept: float = 0.0
        self._classes: NDArray[np.int_] | None = None
        self.fitted = False

    def fit(self, X: object, y: object) -> TriageModel:
        clf = LogisticRegression(class_weight="balanced", max_iter=1000)
        clf.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        self._coef = np.asarray(clf.coef_[0], dtype=float)
        self._intercept = float(clf.intercept_[0])
        self._classes = np.asarray(clf.classes_, dtype=int)
        self.fitted = True
        return self

    def predict_proba(self, X: object) -> NDArray[np.float64]:
        """Return ``P(incident)`` for each row of ``X`` (pure NumPy)."""
        if self._coef is None:
            raise RuntimeError(_UNFITTED)
        z = np.asarray(X, dtype=float) @ self._coef + self._intercept
        return _sigmoid(np.asarray(z, dtype=float))

    @property
    def coef(self) -> NDArray[np.float64]:
        """Per-feature logit coefficients, in canonical feature order."""
        if self._coef is None:
            raise RuntimeError(_UNFITTED)
        return self._coef

    @property
    def intercept(self) -> float:
        if self._coef is None:
            raise RuntimeError(_UNFITTED)
        return self._intercept

    def save(self, path: str | Path) -> None:
        """Persist the fitted weights to a pickle-free ``.npz`` artifact."""
        if self._coef is None or self._classes is None:
            raise RuntimeError(_UNFITTED)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            np.savez(
                fh,
                coef=self._coef,
                intercept=np.array([self._intercept], dtype=float),
                classes=self._classes,
            )

    @classmethod
    def load(cls, path: str | Path) -> TriageModel:
        """Load weights from a ``.npz`` artifact without deserialising code."""
        data = np.load(Path(path), allow_pickle=False)
        model = cls()
        model._coef = np.asarray(data["coef"], dtype=float)
        model._intercept = float(np.asarray(data["intercept"], dtype=float).reshape(-1)[0])
        model._classes = np.asarray(data["classes"], dtype=int)
        model.fitted = True
        return model
