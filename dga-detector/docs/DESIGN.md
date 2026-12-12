# Design — DGA Detector

## 1. Problem & requirements
Decide whether a domain name was produced by a **domain generation algorithm**
(DGA) — the rendezvous mechanism malware uses to reach its command-and-control —
from the domain string alone. Scope is a self-contained, deployable service built
around a from-scratch recurrent model.

**Functional**
- Classify a domain as `legit` or `dga` with a probability.
- Expose the per-character suspicion trajectory (the model's running judgement as
  it reads the name) as the explanation.
- Serve over HTTP with input validation and a health probe.

**Non-functional**
- No deep-learning framework — the embedding, LSTM cell and backprop-through-time
  are implemented directly on NumPy, and the gradients are numerically checked in CI.
- Deterministic training from a fixed seed; model baked into the container image.
- Full quality/security gate before any release.

## 2. Architecture
```
domain ──▶ features.encode ──▶ int sequence (char vocab, 0 = pad/unknown)
                                   │
                    model.CharLSTM │  embedding → LSTM cell (BPTT) → dense → sigmoid
                                   ▼
                    explain.explain ──▶ per-character running P(DGA) trajectory
                                   │
                    pipeline.DGAPipeline ──▶ Verdict(predicted, confidence, trajectory)
                                   │
                    api (FastAPI)  ▼  POST /classify · GET /health
```

Layers are thin and single-purpose: `features` (domain→sequence contract), `model`
(the LSTM and its persistence), `explain` (forward pass → evidence), `pipeline`
(compose), `api` (transport). Each is unit-tested in isolation.

## 3. The model (from scratch)
- **Embedding** matrix maps each character index to a dense vector.
- **LSTM cell**: input/forget/output gates + candidate, standard recurrence. The
  forget-gate bias is initialised to 1 so the cell retains early context.
- **Dense + sigmoid** head on the final hidden state; binary cross-entropy loss.
- **BPTT** is hand-derived: the gradient flows back through the sigmoid and dense
  layer into the final hidden state, then unrolls through every timestep (gate
  derivatives, cell-state carry, embedding gradient scatter).
- **Training**: mini-batch gradient descent with gradient-norm **clipping** (LSTMs
  are prone to exploding gradients) and a per-epoch learning-rate decay.

The backward pass is verified against finite differences in `tests/test_model.py`
(`test_gradients_match_numerical`), so CI fails if the math ever drifts.

## 4. Tech stack & rationale
| Concern | Choice | Why |
|---|---|---|
| Model | NumPy only | No framework needed at this scale; every line auditable; tiny model file |
| API | FastAPI + Pydantic | Declarative validation, typed, async-ready |
| Data | CSV (no pickle) | Safe to load; human-readable; reproducible from a seed |
| Container | python:3.11-slim, model baked at build | Immutable, boots ready to serve |
| CI | ruff · mypy · bandit · pip-audit · pytest-cov · Trivy | Quality + SAST + dependency + container gate |

## 5. Data contract
Input is normalised (lower-case, scheme/`www.`/path stripped, truncated to 45
chars) and mapped to character indices; unknown characters map to 0. The families
are synthetic (see the model card) and defined once in `generate.py`, shared by the
data script and the tests so training and test data cannot drift apart.

## 6. Security
- Stateless; no persistence, no PII, no write paths.
- All input schema-validated at the edge; dataset loaded from CSV, never pickle.
- Model path is the only configuration, via `DGADETECT_MODEL_PATH`.
- Three automated security gates run in CI (code, dependencies, image).

## 7. Scalability
Stateless, so it scales horizontally behind a load balancer. Inference is a single
pass over ≤ 45 characters — sub-millisecond on CPU — so the model is never the
bottleneck.
