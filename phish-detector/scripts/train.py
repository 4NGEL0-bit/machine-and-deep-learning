"""Train the Naive Bayes model, print an honest report, export browser weights."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from phishdetect.features import tokenize
from phishdetect.model import NaiveBayes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/urls.csv")
    ap.add_argument("--model", default="models/phishdetect.npz")
    ap.add_argument("--weights", default="demo/weights.json")
    args = ap.parse_args()

    urls, labels = [], []
    with Path(args.data).open() as fh:
        for row in csv.DictReader(fh):
            urls.append(row["url"])
            labels.append(int(row["label"]))
    X = [tokenize(u) for u in urls]
    y = np.array(labels)

    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.25, random_state=0, stratify=y)
    model = NaiveBayes().fit([X[i] for i in tr], y[tr])

    Xte = [X[i] for i in te]
    proba = model.predict_proba(Xte)
    pred = (proba >= 0.5).astype(int)
    print(classification_report(y[te], pred, target_names=["legit", "phish"], digits=3))
    print(f"ROC-AUC: {roc_auc_score(y[te], proba):.3f}\n")

    top = sorted(model.delta.items(), key=lambda kv: kv[1], reverse=True)
    print("most phishy tokens:", ", ".join(t for t, _ in top[:10]))
    print("most legit tokens :", ", ".join(t for t, _ in top[-10:]))

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    Path(args.weights).write_text(json.dumps(model.weights()))
    print(f"\nsaved model -> {args.model} ; browser weights -> {args.weights}")


if __name__ == "__main__":
    main()
