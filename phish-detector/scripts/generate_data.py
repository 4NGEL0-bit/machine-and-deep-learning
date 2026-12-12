"""Generate a synthetic legit-vs-phishing URL corpus as CSV (url,label)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from phishdetect.generate import gen_sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="data/urls.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["url", "label"])
        for _ in range(args.n):
            url, label = gen_sample(rng)
            w.writerow([url, label])
    print(f"wrote {args.n} urls -> {out}")


if __name__ == "__main__":
    main()
