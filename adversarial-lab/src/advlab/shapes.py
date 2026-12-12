"""Synthetic shape-image dataset, shared by the data script and the tests.

Five filled shapes on a 20x20 greyscale grid with position/size jitter and light
noise. Clearly separable by a human — which is the whole point: an adversarial
perturbation will flip the model while the shape still plainly reads as itself.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

IMG = 20
N = IMG * IMG
CLASSES = ("circle", "square", "triangle", "cross", "diamond")
C = len(CLASSES)


def gen_image(cls: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Return a flattened (400,) image in [0, 1] for the given class index."""
    g = np.zeros((IMG, IMG))
    cx = IMG / 2 + rng.uniform(-2, 2)
    cy = IMG / 2 + rng.uniform(-2, 2)
    r = rng.uniform(5.5, 8.0)
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    if cls == 0:  # circle
        g[(xx - cx) ** 2 + (yy - cy) ** 2 <= r**2] = 1.0
    elif cls == 1:  # square
        g[(np.abs(xx - cx) <= r * 0.8) & (np.abs(yy - cy) <= r * 0.8)] = 1.0
    elif cls == 2:  # triangle
        for y in range(IMG):
            half = (y - (cy - r)) / (2 * r) * r
            if half > 0:
                g[y, int(cx - half) : int(cx + half)] = 1.0
    elif cls == 3:  # cross
        t = r * 0.35
        g[(np.abs(xx - cx) <= t) & (np.abs(yy - cy) <= r)] = 1.0
        g[(np.abs(yy - cy) <= t) & (np.abs(xx - cx) <= r)] = 1.0
    else:  # diamond
        g[np.abs(xx - cx) + np.abs(yy - cy) <= r] = 1.0
    g = g + rng.normal(0, 0.06, (IMG, IMG))
    return np.clip(g, 0, 1).ravel()


def gen_dataset(n: int, rng: np.random.Generator) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    X, y = [], []
    for _ in range(n):
        c = int(rng.integers(0, C))
        X.append(gen_image(c, rng))
        y.append(c)
    return np.array(X), np.array(y)
