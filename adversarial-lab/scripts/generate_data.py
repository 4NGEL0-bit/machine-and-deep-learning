"""Generate the synthetic shape dataset -> data/shapes.npz (plain arrays, no pickle)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from advlab.shapes import gen_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="data/shapes.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X, y = gen_dataset(args.n, rng)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X.astype(np.float32), y=y.astype(np.int64))
    print(f"wrote {args.n} shapes -> {out}")


if __name__ == "__main__":
    main()
