"""Train the char-LSTM, print an honest report (incl. per-family recall), export weights."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from dgadetect.features import encode
from dgadetect.model import CharLSTM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/domains.csv")
    ap.add_argument("--model", default="models/dgadetect.npz")
    ap.add_argument("--weights", default="demo/weights.json")
    ap.add_argument("--epochs", type=int, default=14)
    args = ap.parse_args()

    domains, labels, fams = [], [], []
    with Path(args.data).open() as fh:
        for row in csv.DictReader(fh):
            domains.append(row["domain"])
            labels.append(int(row["label"]))
            fams.append(row["family"])
    X = [encode(d) for d in domains]
    y = np.array(labels)

    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.25, random_state=0, stratify=y)
    Xtr = [X[i] for i in tr]
    Xte = [X[i] for i in te]

    model = CharLSTM(hidden=48, emb=16).fit(Xtr, y[tr], epochs=args.epochs)

    proba = model.predict_proba(Xte)
    pred = (proba >= 0.5).astype(int)
    print(classification_report(y[te], pred, target_names=["legit", "dga"], digits=3))
    print(f"ROC-AUC: {roc_auc_score(y[te], proba):.3f}\n")

    # honest per-DGA-family recall: which families slip past?
    print("per-family recall (fraction correctly flagged):")
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, p in zip(te, pred, strict=True):
        by_fam[fams[i]].append(int(p == y[i]))
    for fam in sorted(by_fam):
        hits = by_fam[fam]
        print(f"  {fam:8s} {sum(hits) / len(hits):.3f}  (n={len(hits)})")

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"\nsaved model -> {args.model}")

    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    Path(args.weights).write_text(json.dumps(model.weights()))
    print(f"exported browser weights -> {args.weights}")


if __name__ == "__main__":
    main()
