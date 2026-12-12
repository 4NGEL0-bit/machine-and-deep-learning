# Design — Adversarial Lab

## 1. Problem & requirements
Demonstrate, end to end, that a confident image classifier can be **evaded by a
perturbation too small for a human to notice**, and that a defense (**adversarial
training**) measurably — but incompletely — restores robustness.

**Functional**
- A from-scratch classifier for 5 synthetic shapes.
- Two evasion attacks, FGSM and PGD, that flip the prediction within an L-infinity
  budget `eps`.
- A defense: a second model trained on adversarial examples.
- Serve classification and attack over HTTP.

**Non-functional**
- No deep-learning framework — the MLP, its backprop, **and the gradient of the loss
  with respect to the input** are implemented directly on NumPy. The input gradient
  is the crux of every attack and is numerically gradient-checked in CI.
- Deterministic; models baked into the container; full quality/security gate.

## 2. Architecture
```
image(400) ──▶ model.MLP ──▶ softmax(5)                     [classification]
                    │  input_grad = ∂loss/∂image
                    ▼
            attacks.fgsm / attacks.pgd ──▶ adversarial image (‖δ‖∞ ≤ eps, pixels∈[0,1])
                    │
            pipeline.AdversarialPipeline ──▶ AttackResult(original, adversarial, δ, fooled)
                    │
            api (FastAPI)  ▼  POST /classify · POST /attack · GET /health
```

Layers are thin and single-purpose: `shapes` (data), `model` (MLP + the input
gradient), `attacks` (FGSM/PGD, depending only on `input_grad`), `pipeline`
(compose), `api` (transport). Each is unit-tested in isolation.

## 3. The model & attacks (from scratch)
- **MLP**: input → hidden (ReLU) → softmax, cross-entropy, mini-batch GD. Standard
  backprop for the weights.
- **Input gradient**: the same backward pass, carried one step further into the input
  (`dz1 @ W1ᵀ`). This is what makes the model *attackable*.
- **FGSM**: `x + eps · sign(∂loss/∂x)`, clipped to `[0,1]` — one step, the classic
  single-shot attack.
- **PGD**: iterate small signed steps, projecting back into the L-infinity ball of
  radius `eps` and the valid pixel range each step — strictly stronger than FGSM.
- **Adversarial training (defense)**: regenerate each training batch with FGSM before
  the gradient step, so the model learns on perturbed inputs.

## 4. Tech stack & rationale
| Concern | Choice | Why |
|---|---|---|
| Model/attacks | NumPy only | The input gradient is the whole point; every line auditable |
| API | FastAPI + Pydantic | Declarative validation, typed |
| Data/models | `.npz` arrays (no pickle) | Safe to load; reproducible from a seed |
| Container | python:3.11-slim, model baked at build | Immutable, boots ready to serve |
| CI | ruff · mypy · bandit · pip-audit · pytest-cov · Trivy | Quality + SAST + dependency + container gate |

## 5. Security
- Stateless; no persistence, no PII, no write paths; input schema-validated at the edge.
- The attacks act only on the project's own synthetic model — a robustness teaching
  artifact, not a tool against third-party systems.
- Three automated security gates run in CI (code, dependencies, image).

## 6. Scalability
Stateless; scales horizontally. A classification is one small matrix multiply; an
attack is a handful of them. Neither is a bottleneck.
