# Security

## Reporting a vulnerability
Open a private security advisory on the repository, or contact the maintainer
directly. Please do not open a public issue for a suspected vulnerability.

## Scope & posture
- The service is stateless, exposes no write operations, and handles no PII.
- Request input is schema-validated (a host with a dot); malformed input is `422`.
- Configuration is via environment variables only; no secrets are committed.
- The model is pure NumPy; data and model load from CSV / NPZ arrays (no `pickle`,
  `allow_pickle=False`), so nothing executes on load.

## Automated checks (run in CI on every push)
- **bandit** — static analysis of the source for insecure patterns.
- **pip-audit** — known-CVE audit of all dependencies.
- **trivy** — vulnerability scan of the built container image.

## Supported versions
The latest tagged release (`1.x`) receives fixes.
