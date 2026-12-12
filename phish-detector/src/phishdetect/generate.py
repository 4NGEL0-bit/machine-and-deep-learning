"""Synthetic URL generator shared by the data script and the tests.

Legit URLs deliberately include real login/secure/account pages on good TLDs, so the
model can't win on a single keyword — it has to weigh structure (TLD, hyphenated
lookalikes, IP hosts, deep subdomains) too. That overlap is what makes the task
realistic rather than trivially separable.
"""

from __future__ import annotations

import numpy as np

BRANDS = [
    "paypal",
    "apple",
    "amazon",
    "microsoft",
    "google",
    "netflix",
    "chase",
    "wellsfargo",
    "facebook",
    "instagram",
    "dropbox",
    "linkedin",
]
WORDS = [
    "home",
    "shop",
    "news",
    "blog",
    "store",
    "help",
    "docs",
    "team",
    "cloud",
    "mail",
    "photos",
    "music",
    "dev",
    "app",
    "search",
    "watch",
    "support",
]
# tokens that appear on BOTH legit and phishing pages (the overlap that makes it hard)
SHARED = ["login", "secure", "account", "signin", "verify"]
PHISH_ONLY = ["webscr", "suspended", "unlock", "billing", "confirm", "update", "alert", "wp-admin"]
TLDS_OK = [".com", ".org", ".net", ".io", ".co", ".gov", ".edu"]
TLDS_BAD = [".xyz", ".top", ".info", ".tk", ".click", ".support", ".zip", ".rest"]
_HEX = "abcdef0123456789"


def gen_legit(rng: np.random.Generator) -> str:
    base = str(rng.choice(BRANDS if rng.random() < 0.5 else WORDS))
    host = ("www." if rng.random() < 0.35 else "") + base + str(rng.choice(TLDS_OK))
    # real sites host login/secure/account pages too
    if rng.random() < 0.4:
        sub = str(rng.choice(SHARED))
        host = sub + "." + host if rng.random() < 0.5 else host + "/" + sub
    if rng.random() < 0.4:
        host += "/" + str(rng.choice(WORDS))
    return host


def gen_phish(rng: np.random.Generator) -> str:
    brand = str(rng.choice(BRANDS))
    # ~38% live on a COMPROMISED legitimate domain: good TLD, phishing only in the
    # path. These collide with real login pages and are the model's hard class.
    if rng.random() < 0.38:
        host = str(rng.choice(WORDS + BRANDS)) + str(rng.choice(TLDS_OK))
        path = "/".join(
            str(rng.choice(["wp-admin", "wp-content", brand, *SHARED, *PHISH_ONLY]))
            for _ in range(int(rng.integers(2, 4)))
        )
        return f"{host}/{path}"
    style = int(rng.integers(0, 4))
    if style == 0:  # hyphenated lookalike on a bad TLD
        parts = [brand, str(rng.choice(SHARED)), str(rng.choice(PHISH_ONLY))]
        return "-".join(parts) + str(rng.choice(TLDS_BAD))
    if style == 1:  # brand as a subdomain of a random host
        rand = "".join(str(rng.choice(list(_HEX))) for _ in range(6))
        return f"{brand}.{rng.choice(SHARED)}.{rand}{rng.choice(TLDS_BAD)}"
    if style == 2:  # IP host with the brand in the path
        ip = ".".join(str(int(rng.integers(1, 255))) for _ in range(4))
        return f"{ip}/{brand}/{rng.choice(PHISH_ONLY)}"
    # brand glued to a token on a bad TLD, suspicious path
    return f"{brand}{rng.choice(SHARED)}{rng.choice(TLDS_BAD)}/{rng.choice(PHISH_ONLY)}"


def gen_sample(rng: np.random.Generator) -> tuple[str, int]:
    if rng.random() < 0.5:
        return gen_legit(rng), 0
    return gen_phish(rng), 1
