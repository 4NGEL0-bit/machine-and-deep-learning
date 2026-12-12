# Model Card — Phish Detector

## Overview
A from-scratch multinomial Naive Bayes classifier that labels a URL `legit` or
`phish` from its tokens, and reports each token's signed contribution to the verdict.

- **Technique:** multinomial Naive Bayes, Laplace-smoothed, implemented on NumPy.
- **Interpretability:** the score is `bias + Σ delta(token)`, so every token's
  influence is exact and visible — no post-hoc explanation.

## Intended use
A reference implementation and portfolio demonstration of an interpretable,
from-scratch classifier with a full production lifecycle. It is a teaching artifact,
**not** a production URL blocklist, and should not be the sole basis for blocking traffic.

## Training & evaluation data
Synthetic URLs. Legit URLs include real login/secure/account pages on good TLDs;
phishing URLs span hyphenated lookalikes, brand-subdomain tricks, IP-literal hosts,
and — importantly — **compromised legitimate domains** (a good TLD with a phishing
path), which collide with real login pages. Train/test split is 75/25, stratified.

## Metrics
On a held-out synthetic test set (6,000 URLs):

| Metric | Value |
|---|---|
| Accuracy | **0.975** |
| ROC-AUC | **0.991** |
| Legit recall | 1.000 |
| Phish recall | 0.951 |

Most phishy tokens: `wp`, `admin`, `__ip__`, `update`, `confirm`, `suspended`,
`webscr`. Most legit tokens: `www`, `com`, `org`, `edu`, `search`, `docs`, `home`.

## The honest part
Legit recall is perfect and obvious phishing (bad TLDs, IP hosts, lookalikes) is
caught cleanly — but **phish recall is 0.951**: the ~5% that evades is the
*compromised-legitimate-domain* class, where the host looks normal and only the path
betrays it. That mirrors the real blind spot of URL-only detection and is exactly why
production systems add WHOIS age, TLS/certificate, page-content and reputation
signals on top. Naive Bayes also assumes token independence, which URLs violate
(tokens co-occur); it is a strong, transparent baseline, not a final answer.

## Limitations
- Synthetic data; real URLs have far larger, shifting vocabularies and adversaries
  who adapt. Expect lower numbers in the wild.
- URL string only — no host age, certificate, redirect chain, or page content.
- Token-independence assumption; unknown tokens fall back to a neutral default.

## Ethical & security considerations
Synthetic data only. As a URL-only teaching model it would raise false positives on
unusual-but-legitimate URLs, so it must not gate real traffic on its own.

## Reproducibility
```bash
pip install -e ".[dev]"
python scripts/generate_data.py --n 6000   # fixed-seed synthetic URLs
python scripts/train.py                     # trains, prints the report above, writes model + weights
```
