"""Train the detector and persist the artifact, with a per-class report.

Usage::

    python scripts/train.py --data data/connections.csv --out models/ids.npz
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from ids.features import CLASSES, FEATURE_NAMES
from ids.model import IDSModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/connections.csv")
    parser.add_argument("--out", default="models/ids.npz")
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    features = frame[list(FEATURE_NAMES)].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=42
    )

    model = IDSModel().fit(x_train, y_train)
    predicted = model.predict(x_test)

    print(classification_report(y_test, predicted, labels=list(CLASSES), zero_division=0))
    print("confusion matrix (rows = true, cols = predicted):")
    print("           " + "  ".join(f"{c:>6}" for c in CLASSES))
    matrix = confusion_matrix(y_test, predicted, labels=list(CLASSES))
    for name, row in zip(CLASSES, matrix, strict=True):
        print(f"{name:>8}   " + "  ".join(f"{v:>6}" for v in row))

    model.save(args.out)
    print(f"\nsaved model -> {args.out}")


if __name__ == "__main__":
    main()
