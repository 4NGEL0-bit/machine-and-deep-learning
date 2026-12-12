"""Train the triage model on a labelled dataset and persist the artifact.

Usage::

    python scripts/train.py --data data/sample_alerts.csv --out models/triage.npz
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split

from triage.features import FEATURE_NAMES
from triage.model import TriageModel
from triage.pipeline import DEFAULT_THRESHOLD


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sample_alerts.csv")
    parser.add_argument("--out", default="models/triage.npz")
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    features = frame[list(FEATURE_NAMES)].to_numpy(dtype=float)
    labels = frame["label"].to_numpy(dtype=int)

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=42
    )

    model = TriageModel().fit(x_train, y_train)
    proba = model.predict_proba(x_test)
    predicted = (proba >= DEFAULT_THRESHOLD).astype(int)

    print(classification_report(y_test, predicted, target_names=["benign", "incident"]))
    print(
        f"threshold={DEFAULT_THRESHOLD}  "
        f"precision={precision_score(y_test, predicted):.3f}  "
        f"recall={recall_score(y_test, predicted):.3f}"
    )

    model.save(args.out)
    print(f"saved model -> {args.out}")


if __name__ == "__main__":
    main()
