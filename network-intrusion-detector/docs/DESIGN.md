# Design — Network Intrusion Detector

## 1. Requirements

**Problem.** Network connections must be triaged at volume into normal traffic and
attack families, so defenders know not just *that* something is wrong but *what*.

**Goal.** Classify each connection into one of five families — normal, DoS, probe,
R2L, U2R — with a probability distribution and the model's blind spots made visible.

**Functional**
- Classify a single connection record into one of five families.
- Return the full per-class probability distribution and global feature importances.
- Flag attack vs normal.

**Non-functional**
- Deterministic, reproducible training.
- Robust to class imbalance (rare R2L/U2R families).
- Deployable as a stateless HTTP service; sub-10ms inference.

**Out of scope.** Packet capture / flow extraction (the service consumes parsed
feature vectors), storage, and the UI.

## 2. System design

```
connection ─▶ features.py ─▶ model.py ─▶ explain.py ─▶ pipeline.py ─▶ api.py ─▶ HTTP
           (8-feature vec)  (RandomForest)  (probs +     (verdict)      (FastAPI)
                                            importances)
```

- **features.py** — the data contract: a validated 8-feature vector + the class set.
- **model.py** — class-weighted random forest; `save`/`load` a pickle-free `.npz` forest dump, inference a pure-NumPy tree walk matching sklearn exactly.
- **explain.py** — per-connection class probabilities + global feature importances.
- **pipeline.py** — composes features → forest → explanation into one verdict.
- **api.py** — FastAPI service; model loaded once and cached; path from env.

## 3. Tech stack & rationale

| Choice | Why |
|---|---|
| Python + scikit-learn | Random forests are the standard for tabular intrusion data. |
| RandomForestClassifier | Non-linear family boundaries, no scaling, feature importances. |
| FastAPI + Pydantic | Typed validation, free OpenAPI docs. |
| NumPy `.npz` | Pickle-free model persistence — loading never executes code (unlike joblib/pickle). |
| Docker / GitHub Actions | Reproducible deploy + CI gate. |

## 4. Data model

**No database.** The service is **stateless** — it holds a loaded forest and scores
request payloads in memory. No persistence, no schema.

A stateful successor (storing labelled connections to retrain and track drift) would
add a `connections` table — `(id, received_at, features JSON, predicted, confidence,
analyst_label, labeled_at)` — but that is out of scope here.

## 5. Security

- Input validated by Pydantic, bounded to `[0,1]`; malformed input → `422`.
- No secrets; configuration is a model path via env var.
- CI runs `bandit` (code), `pip-audit` (dependencies) and `trivy` (container). See
  `SECURITY.md`.
- No write operations, no PII.

## 6. Scalability

Stateless + cached in-memory forest → **horizontal** scaling: N replicas behind a
load balancer, each loading the same artifact on boot. No shared state.

## 7. Quality

Typed throughout (`mypy --strict`) and linted (`ruff`); unit tests with a coverage
gate, security scanning (`bandit`, `pip-audit`, Trivy) and a model card, all enforced
in CI on every push.
