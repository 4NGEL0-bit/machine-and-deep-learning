"""Turn a URL into the tokens the Naive Bayes model counts.

A URL is split on its structural separators into lowercase tokens; purely numeric
runs are dropped (they carry little signal and would bloat the vocabulary). A few
lexical signals that phishing URLs lean on are appended as synthetic tokens so the
same model can weigh them: an IP-literal host, an ``@`` redirect trick, an unusually
long host, and many subdomain levels.
"""

from __future__ import annotations

import re

CLASSES = ("legit", "phish")
_SPLIT = re.compile(r"[\/\.\-\_\?\=\&\:\@0-9]+")
_IP = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}")


def _strip_scheme(url: str) -> str:
    u = url.strip().lower()
    for pre in ("http://", "https://"):
        if u.startswith(pre):
            u = u[len(pre) :]
    return u


def tokenize(url: str) -> list[str]:
    """Return the list of feature tokens for a URL (structural + lexical)."""
    u = _strip_scheme(url)
    host = u.split("/")[0]
    toks = [t for t in _SPLIT.split(u) if t]
    if _IP.match(host):
        toks.append("__ip__")
    if "@" in u:
        toks.append("__at__")
    if len(host) > 30:
        toks.append("__longhost__")
    if host.count(".") >= 3:
        toks.append("__subdomains__")
    return toks


def valid_url(url: str) -> bool:
    u = _strip_scheme(url)
    return len(u) >= 3 and "." in u.split("/")[0]
