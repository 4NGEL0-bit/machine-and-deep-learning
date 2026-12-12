"""The detector: a class-weighted random forest over connection features.

A random forest is the workhorse for tabular intrusion data — it handles mixed
feature scales without preprocessing, captures the non-linear boundaries between
attack families, and exposes feature importances for threat hunting.
``class_weight="balanced"`` keeps the rare families (R2L, U2R) from being
swamped by normal traffic.

Training uses scikit-learn, but the fitted forest is then exported to a plain
NumPy ``.npz`` array dump — the node arrays of every tree (children, split
feature, threshold, leaf class distributions) plus the class labels and feature
importances. Inference walks those arrays in pure NumPy and reproduces
scikit-learn's ``predict_proba`` exactly. Loading a model therefore never
executes code, unlike a ``joblib``/``pickle`` artifact, which deserialises
arbitrary Python on load and is a known remote-code-execution vector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from .features import CLASSES

_UNFITTED = "model is not fitted; call fit() or load() first"


class IDSModel:
    """Class-weighted random forest with pickle-free persistence.

    After :meth:`fit`, only plain arrays are kept, so :meth:`predict_proba` is a
    pure-NumPy tree walk and :meth:`save`/:meth:`load` round-trip through ``.npz``
    without pickle while matching scikit-learn's probabilities exactly.
    """

    def __init__(self, n_estimators: int = 200) -> None:
        self.n_estimators = n_estimators
        self._cl: NDArray[np.int64] | None = None  # children_left  (T, max_nodes)
        self._cr: NDArray[np.int64] | None = None  # children_right (T, max_nodes)
        self._feat: NDArray[np.int64] | None = None  # split feature (T, max_nodes)
        self._thr: NDArray[np.float64] | None = None  # threshold    (T, max_nodes)
        self._val: NDArray[np.float64] | None = None  # leaf dist    (T, max_nodes, C)
        self._classes: NDArray[np.str_] | None = None
        self._importances: NDArray[np.float64] | None = None
        self.fitted = False

    def fit(self, X: object, y: object) -> IDSModel:
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(np.asarray(X, dtype=float), np.asarray(y))
        self._export(clf)
        self.fitted = True
        return self

    def _export(self, clf: RandomForestClassifier) -> None:
        trees = [est.tree_ for est in clf.estimators_]
        n_trees = len(trees)
        max_nodes = max(t.node_count for t in trees)
        n_classes = len(clf.classes_)
        cl = np.full((n_trees, max_nodes), -1, dtype=np.int64)
        cr = np.full((n_trees, max_nodes), -1, dtype=np.int64)
        feat = np.full((n_trees, max_nodes), -2, dtype=np.int64)
        thr = np.zeros((n_trees, max_nodes), dtype=np.float64)
        val = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float64)
        for i, t in enumerate(trees):
            n = t.node_count
            cl[i, :n] = t.children_left
            cr[i, :n] = t.children_right
            feat[i, :n] = t.feature
            thr[i, :n] = t.threshold
            val[i, :n] = t.value.reshape(n, -1)
        self._cl, self._cr, self._feat, self._thr, self._val = cl, cr, feat, thr, val
        self._classes = np.asarray([str(c) for c in clf.classes_], dtype=np.str_)
        self._importances = np.asarray(clf.feature_importances_, dtype=float)

    def predict_proba(self, X: object) -> NDArray[np.float64]:
        """Per-class probabilities, columns ordered as :data:`classes`."""
        if (
            self._feat is None
            or self._cl is None
            or self._cr is None
            or self._thr is None
            or self._val is None
        ):
            raise RuntimeError(_UNFITTED)
        cl, cr, feat, thr, val = self._cl, self._cr, self._feat, self._thr, self._val
        xq = np.asarray(X, dtype=float)
        n_samples = xq.shape[0]
        n_trees, _n_nodes, n_classes = val.shape
        rows = np.arange(n_samples)
        acc = np.zeros((n_samples, n_classes), dtype=float)
        for i in range(n_trees):
            node = np.zeros(n_samples, dtype=np.int64)
            while True:
                f = feat[i, node]
                leaf = f < 0
                if bool(leaf.all()):
                    break
                safe_f = np.where(f >= 0, f, 0)
                go_left = xq[rows, safe_f] <= thr[i, node]
                nxt = np.where(go_left, cl[i, node], cr[i, node])
                node = np.where(leaf, node, nxt)
            leaf_val = val[i, node]
            acc += leaf_val / leaf_val.sum(axis=1, keepdims=True)
        proba: NDArray[np.float64] = acc / n_trees
        return proba

    def predict(self, X: object) -> NDArray[np.str_]:
        if self._classes is None:
            raise RuntimeError(_UNFITTED)
        proba = self.predict_proba(X)
        return np.asarray(self._classes[proba.argmax(axis=1)], dtype=np.str_)

    @property
    def classes(self) -> list[str]:
        if self._classes is None:
            raise RuntimeError(_UNFITTED)
        return [str(c) for c in self._classes]

    @property
    def importances(self) -> NDArray[np.float64]:
        """Global feature importances, in canonical feature order."""
        if self._importances is None:
            raise RuntimeError(_UNFITTED)
        return self._importances

    def save(self, path: str | Path) -> None:
        """Persist the fitted forest to a pickle-free ``.npz`` artifact."""
        cl, cr, feat = self._cl, self._cr, self._feat
        thr, val, classes, imp = self._thr, self._val, self._classes, self._importances
        if (
            cl is None
            or cr is None
            or feat is None
            or thr is None
            or val is None
            or classes is None
            or imp is None
        ):
            raise RuntimeError(_UNFITTED)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            np.savez_compressed(
                fh,
                children_left=cl,
                children_right=cr,
                feature=feat,
                threshold=thr,
                value=val,
                classes=classes,
                importances=imp,
            )

    @classmethod
    def load(cls, path: str | Path) -> IDSModel:
        """Load the forest from a ``.npz`` artifact without deserialising code."""
        data = np.load(Path(path), allow_pickle=False)
        model = cls()
        model._cl = np.asarray(data["children_left"], dtype=np.int64)
        model._cr = np.asarray(data["children_right"], dtype=np.int64)
        model._feat = np.asarray(data["feature"], dtype=np.int64)
        model._thr = np.asarray(data["threshold"], dtype=np.float64)
        model._val = np.asarray(data["value"], dtype=np.float64)
        model._classes = np.asarray(data["classes"], dtype=np.str_)
        model._importances = np.asarray(data["importances"], dtype=float)
        model.n_estimators = int(model._val.shape[0])
        model.fitted = True
        return model


# Re-exported for callers that want the canonical label set without a model.
ALL_CLASSES = CLASSES
