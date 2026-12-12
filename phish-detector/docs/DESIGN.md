# Design — Phish Detector

## 1. Problem & requirements
Flag phishing URLs from the URL string alone, and show *why* — which tokens pushed
the verdict. Scope is a self-contained, deployable service around a from-scratch,
fully interpretable classifier.

**Functional**
- Classify a URL as `legit` or `phish` with a probability.
- Return each token's signed contribution (its phishing log-odds) as the explanation.
- Serve over HTTP with input validation and a health probe.

**Non-functional**
- No ML framework — multinomial Naive Bayes implemented directly on NumPy.
- Deterministic training; model baked into the container; full quality/security gate.

## 2. Architecture
```
url ──▶ features.tokenize ──▶ structural tokens + lexical signals (__ip__, __at__, …)
                                   │
                    model.NaiveBayes │  per-token log-odds  delta(t)=logP(t|phish)-logP(t|legit)
                                   ▼
                    explain.explain ──▶ per-token contributions + P(phish)=sigmoid(Σ delta)
                                   │
                    pipeline.PhishPipeline ──▶ Verdict(predicted, confidence, tokens)
                                   │
                    api (FastAPI)  ▼  POST /classify · GET /health
```

Each layer is thin and unit-tested: `features` (URL→tokens), `model` (the classifier
and its persistence), `explain` (forward pass → evidence), `pipeline` (compose),
`api` (transport).

## 3. The model (from scratch)
Multinomial Naive Bayes with Laplace smoothing. Training reduces to counting token
frequencies per class; the decision is purely additive:

- `delta(t) = log P(t|phish) − log P(t|legit)` — a token's signed evidence.
- `log-odds(url) = bias + Σ delta(t)`, and `P(phish) = sigmoid(log-odds)`.

Because the score is a sum of independent per-token contributions, the model is
**inherently interpretable** — no post-hoc attribution needed. The demo renders
`delta(t)` for every token directly.

## 4. Tech stack & rationale
| Concern | Choice | Why |
|---|---|---|
| Model | NumPy only | NB is counts + logs; every number is auditable and explainable |
| API | FastAPI + Pydantic | Declarative validation, typed |
| Data/model | CSV / NPZ (`allow_pickle=False`) | Safe to load; reproducible from a seed |
| Container | python:3.11-slim, model baked at build | Immutable, boots ready to serve |
| CI | ruff · mypy · bandit · pip-audit · pytest-cov · Trivy | Quality + SAST + dependency + container gate |

## 5. Data contract
A URL is lower-cased, its scheme stripped, and split on structural separators into
tokens; numeric runs are dropped. Four lexical signals are appended as synthetic
tokens — `__ip__` (IP-literal host), `__at__` (`@` redirect trick), `__longhost__`,
`__subdomains__` — so the same additive model can weigh them. Families are synthetic
(see the model card), defined once in `generate.py` and shared by the data script and
tests so training and test data cannot drift apart.

## 6. Security
Stateless; no persistence, no PII; input validated at the edge; CSV/NPZ loaded without
pickle. Model path is the only configuration. Three security gates run in CI.

## 7. Scalability
Stateless and O(tokens) per request — a few dictionary lookups and a sum. It scales
horizontally and is never the bottleneck.
