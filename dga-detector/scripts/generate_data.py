"""Generate a synthetic legit-vs-DGA domain corpus as CSV (domain,label,family)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from dgadetect.generate import gen_sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="data/domains.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["domain", "label", "family"])
        for _ in range(args.n):
            dom, label, fam = gen_sample(rng)
            w.writerow([dom, label, fam])
    print(f"wrote {args.n} domains -> {out}")


if __name__ == "__main__":
    main()
