# Model Card — Adversarial Lab

## Overview
Two from-scratch NumPy MLPs for 5-class shape classification, and the evasion attacks
that break them:

- **standard** — trained normally.
- **robust** — trained with adversarial examples (FGSM, ε=0.1) each batch.

Attacks: **FGSM** (single-step) and **PGD** (iterative, L-infinity). Both perturb the
input image within a budget `ε` to change the prediction.

## Intended use
A teaching artifact for ML robustness: it shows how a confident classifier is evaded
by imperceptible perturbations, and how adversarial training helps but does not fully
solve the problem. It is **not** a production classifier, and the attacks are for the
project's own model only.

## Training & evaluation data
Synthetic 20×20 greyscale shapes (circle, square, triangle, cross, diamond) with
position/size jitter and light noise, defined once in `shapes.py`. Train/test split
80/20, stratified.

## Metrics
Accuracy on the held-out test set (perturbations are L-infinity, pixels in `[0,1]`):

| Model | clean | FGSM ε=0.05 | FGSM ε=0.1 | FGSM ε=0.2 | PGD ε=0.1 | PGD ε=0.2 |
|---|---|---|---|---|---|---|
| **standard** | 1.000 | 0.688 | **0.156** | 0.006 | **0.111** | 0.000 |
| **robust**   | 0.921 | 0.848 | **0.782** | 0.500 | **0.731** | 0.376 |

(Numbers from a representative run; exact values vary slightly with the seed.)

## What the numbers say — the honest story
- **The standard model is catastrophically fragile.** A perturbation at ε=0.1 — small
  enough that the shape still plainly reads as itself — drops accuracy from 100% to
  ~16% (FGSM) or ~11% (PGD). This is the core lesson of adversarial examples.
- **Adversarial training genuinely helps**: at ε=0.1 the robust model holds ~78%
  (FGSM) / ~73% (PGD) instead of collapsing.
- **It is not free, and not complete.** Robustness costs ~8 points of clean accuracy
  (100% → 92%), **PGD still beats FGSM** at every budget (iterative > single-step),
  and at a large enough ε even the robust model degrades. There is no free lunch —
  which is exactly the state of the art in adversarial ML.

## Limitations
- Synthetic shapes and a shallow MLP; real images, deeper models and stronger attacks
  (PGD with more steps, C&W, AutoAttack) change the exact numbers, not the lesson.
- Defense is evaluated against the same attack family it trained on; robustness to
  unseen attacks is generally weaker.
- L-infinity, untargeted attacks only; targeted and other norms are out of scope.

## Ethical & security considerations
Synthetic model and data only; the attacks target nothing but this project's own
classifier. The intent is to teach why ML security requires robustness testing — not
to provide an evasion tool.

## Reproducibility
```bash
pip install -e ".[dev]"
python scripts/generate_data.py --n 4000   # fixed-seed synthetic shapes
python scripts/train.py                     # trains both models, prints the table above
```
