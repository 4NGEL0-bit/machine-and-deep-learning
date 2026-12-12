# Security

## Reporting a vulnerability
Open a private security advisory on the repository, or contact the maintainer
directly. Please do not open a public issue for a suspected vulnerability.

## Scope & posture
- The service is stateless, exposes no write operations, and handles no PII.
- Request input is schema-validated (exactly 400 pixels in `[0, 1]`; `epsilon` in
  `[0, 1]`; `method` ∈ {fgsm, pgd}); malformed input is rejected with `422`.
- Configuration is via environment variables only; no secrets are committed.
- The model is pure NumPy — no native extensions beyond NumPy/SciPy themselves.
- Data and models load from `.npz` arrays, not `pickle`, so nothing executes on load.

## A note on what this project *is*
This repository demonstrates **evasion attacks against a machine-learning model**
(FGSM, PGD) and a defense (adversarial training). The attacks operate only on the
project's own synthetic model and data — they are a teaching artifact for ML
robustness, not a tool against third-party systems.

## Automated checks (run in CI on every push)
- **bandit** — static analysis of the source for insecure patterns.
- **pip-audit** — known-CVE audit of all dependencies.
- **trivy** — vulnerability scan of the built container image.

## Supported versions
The latest tagged release (`1.x`) receives fixes.
