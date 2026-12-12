# Design — Alert Triage Engine

## 1. Requirements

**Problem.** A security team receives far more alerts than it can read, and almost
all are benign. Triage — deciding what to escalate — is the bottleneck.

**Goal.** Score each alert, auto-close the noise, escalate the rest, and expose the
reason for every decision.

**Functional**
- Classify a single alert as `escalate` or `auto_close`.
- Return a calibrated probability and the per-feature contributions behind it.
- Expose the decision threshold as an operational lever.

**Non-functional**
- Deterministic, reproducible training.
- Explainable decisions (no black box).
- Deployable as a stateless HTTP service.
- Sub-10ms inference per alert.

**Out of scope.** Alert ingestion/transport (the service consumes already-parsed
feature vectors), long-term storage, and the UI (the demo is illustrative).

## 2. System design

```
raw alert ─▶ features.py ─▶ model.py ─▶ explain.py ─▶ pipeline.py ─▶ api.py ─▶ HTTP
          (6-feature vec)  (P(incident)) (coef·value)  (decision+why)  (FastAPI)
```

- **features.py** — the data contract: a validated 6-feature vector in `[0,1]`.
- **model.py** — class-weighted logistic regression; `save`/`load` a pickle-free `.npz` artifact, inference in pure NumPy.
- **explain.py** — exact linear attribution (`coef · value`).
- **pipeline.py** — composes features → model → explanation into one call.
- **api.py** — FastAPI service; model loaded once and cached; path from env.

## 3. Tech stack & rationale

| Choice | Why |
|---|---|
| Python + scikit-learn | Standard for tabular ML; logistic regression is calibrated and interpretable. |
| FastAPI + Pydantic | Typed request validation, free OpenAPI docs, async-ready. |
| NumPy `.npz` | Pickle-free model persistence — loading never executes code (unlike joblib/pickle). |
| Docker | Reproducible, portable deployment. |
| GitHub Actions | CI/CD gate before release. |

## 4. Data model

**No database.** The service is **stateless**: it holds a loaded model artifact and
scores request payloads in memory. There is no persistence, so there is no schema.

A stateful successor (storing analyst verdicts to retrain on) would add a `verdicts`
table — `(id, received_at, features JSON, score, action, analyst_label, labeled_at)` —
but that is explicitly out of scope here.

## 5. Security

- All input is validated by Pydantic and bounded to `[0,1]`; malformed input → `422`.
- No secrets in the codebase; the only configuration is a model path via env var.
- Static analysis (`bandit`), dependency audit (`pip-audit`) and container scan
  (`trivy`) run in CI. See `SECURITY.md`.
- The service exposes no write operations and no PII.

## 6. Scalability

Stateless + a cached in-memory model means the service scales **horizontally**: run N
replicas behind a load balancer, each loading the same artifact on boot. No shared
state, no sticky sessions. Inference is O(features) per request.

## 7. Quality

Typed throughout (`mypy --strict`) and linted (`ruff`); unit tests with a coverage
gate, security scanning (`bandit`, `pip-audit`, Trivy) and a model card, all enforced
in CI on every push.
