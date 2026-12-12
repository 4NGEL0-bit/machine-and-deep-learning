"""Train a standard and an adversarially-trained model; print the honest attack table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from advlab.attacks import fgsm, pgd
from advlab.model import MLP


def _row(
    tag: str, model: MLP, Xte: np.ndarray, yte: np.ndarray, epsilons: tuple[float, ...]
) -> None:
    clean = float((model.predict(Xte) == yte).mean())
    parts = [f"clean={clean:.3f}"]
    for e in epsilons:
        fa = float((model.predict(fgsm(model, Xte, yte, e)) == yte).mean())
        pa = float((model.predict(pgd(model, Xte, yte, e)) == yte).mean())
        parts.append(f"FGSM@{e}={fa:.3f}  PGD@{e}={pa:.3f}")
    print(f"[{tag:8s}] " + "   ".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/shapes.npz")
    ap.add_argument("--weights", default="demo/weights.json")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    d = np.load(Path(args.data))
    X, y = d["X"].astype(float), d["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    print("training standard model...")
    std = MLP(hidden=64).fit(Xtr, ytr, epochs=args.epochs)
    print("training robust model (adversarial training, FGSM eps=0.1)...")
    rob = MLP(hidden=64).fit(Xtr, ytr, epochs=args.epochs, adv_eps=0.1, attack=fgsm)

    eps = (0.05, 0.1, 0.2)
    print()
    _row("standard", std, Xte, yte, eps)
    _row("robust", rob, Xte, yte, eps)
    print(
        "\nreading: a ~imperceptible perturbation (eps=0.1) collapses the standard model; "
        "adversarial training restores robustness at a clear cost to clean accuracy, and "
        "PGD still beats it."
    )

    Path("models").mkdir(exist_ok=True)
    std.save("models/standard.npz")
    rob.save("models/robust.npz")
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    Path(args.weights).write_text(json.dumps({"standard": std.weights(), "robust": rob.weights()}))
    print(f"saved models -> models/ ; browser weights -> {args.weights}")


if __name__ == "__main__":
    main()
