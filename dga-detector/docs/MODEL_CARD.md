# Model Card — DGA Detector

## Overview
A from-scratch character-level LSTM (NumPy only) that classifies a domain name as
`legit` or `dga` (algorithmically generated), with a per-character suspicion
trajectory as its explanation.

- **Architecture:** char embedding → single LSTM layer → dense → sigmoid.
- **Training:** mini-batch gradient descent, BCE loss, gradient clipping, LR decay,
  fixed seed. Backprop-through-time is hand-written and numerically gradient-checked.
- **Artifact:** a single `.npz` holding the embedding, LSTM and dense weights.

## Intended use
A reference implementation and portfolio demonstration of (a) an LSTM with
hand-derived BPTT, and (b) a complete production lifecycle around a model. It is a
teaching artifact, **not** a production DGA blocklist feed, and must not be the sole
basis for blocking real traffic.

## Training & evaluation data
The data is **synthetic**. Legit domains are modelled as dictionary words and
pronounceable brandables; DGA domains are drawn from four family *styles* that
mirror real ones: `random` (high-entropy alphanumeric, conficker/cryptolocker-like),
`hex`, `numeric` (digit-heavy), and `dict` (concatenated dictionary words,
matsnu/suppobox-like). Train/test split is 75/25, stratified by label.

## Metrics
On a held-out synthetic test set (6,000 domains):

| Metric | Value |
|---|---|
| Accuracy | **0.923** |
| ROC-AUC | **0.980** |
| Legit recall | 0.948 |
| DGA recall | 0.899 |

**Per-DGA-family recall** — this is the honest, important part:

| Family | Recall | Note |
|---|---|---|
| `random` | ~1.00 | high entropy — trivially separable |
| `hex` | ~1.00 | high entropy |
| `numeric` | ~1.00 | digit-heavy, distinctive |
| `dict` | **~0.58** | concatenated real words — the hard case |

The model nails entropy-based DGAs and **struggles with dictionary-based DGAs**,
which read almost like legitimate brandable domains. This is not a bug to hide — it
reproduces a well-known real-world result: character-level models are strong against
randomised DGAs and weak against word-based ones, which is exactly why production
systems add lexical/n-gram features, WHOIS and passive-DNS signals on top.

## Limitations
- Synthetic data: real traffic has registrable-domain quirks, IDNs, long tails of
  rare TLDs, and adversaries who adapt — expect lower numbers in the wild.
- A single LSTM layer on the domain string alone; no NXDOMAIN patterns, timing, or
  resolution context that real detectors use.
- The `dict` family failure above is inherent to the string-only approach.

## Ethical & security considerations
Synthetic data only; no real malicious infrastructure is distributed. Because the
model is a teaching artifact, using its output alone to block traffic would produce
false positives on legitimate brandable domains (see the `dict` discussion) and is
out of scope.

## Reproducibility
```bash
pip install -e ".[dev]"
python scripts/generate_data.py --n 6000   # fixed-seed synthetic corpus
python scripts/train.py                     # trains, prints the report above, writes model + weights
```
