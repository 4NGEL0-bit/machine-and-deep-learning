"""Generate a synthetic, labelled intrusion dataset (KDD-style, five classes).

Each class is drawn from its own feature distribution, overlapping enough that
the problem is non-trivial, and imbalanced the way real traffic is: mostly
normal, with the R2L and U2R families rare — the hard part of the task.

Usage::

    python scripts/generate_data.py --n 8000 --out data/connections.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ids.features import FEATURE_NAMES

# Prior probability of each class (imbalanced, like real traffic).
PRIORS: dict[str, float] = {"normal": 0.55, "dos": 0.25, "probe": 0.12, "r2l": 0.06, "u2r": 0.02}

# Per-class mean feature vector, in FEATURE_NAMES order.
MEANS: dict[str, list[float]] = {
    #          dur  src  dst  cnt  srv  serr samesrv dsthost
    "normal": [0.15, 0.45, 0.40, 0.25, 0.30, 0.05, 0.75, 0.30],
    "dos": [0.05, 0.10, 0.05, 0.90, 0.85, 0.80, 0.85, 0.85],
    "probe": [0.10, 0.15, 0.10, 0.45, 0.55, 0.25, 0.20, 0.85],
    "r2l": [0.35, 0.70, 0.30, 0.15, 0.20, 0.10, 0.60, 0.25],
    "u2r": [0.70, 0.80, 0.55, 0.10, 0.15, 0.08, 0.50, 0.20],
}


def _clamp(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def make_connection(rng: np.random.Generator) -> dict[str, float | str]:
    labels = list(PRIORS)
    label = str(rng.choice(labels, p=[PRIORS[c] for c in labels]))
    means = MEANS[label]
    row: dict[str, float | str] = {
        name: _clamp(means[i] + float(rng.normal(0, 0.12))) for i, name in enumerate(FEATURE_NAMES)
    }
    row["label"] = label
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--out", default="data/connections.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [*FEATURE_NAMES, "label"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for _ in range(args.n):
            writer.writerow(make_connection(rng))
    print(f"wrote {args.n} connections -> {out}")


if __name__ == "__main__":
    main()
