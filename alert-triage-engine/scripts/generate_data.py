"""Generate a synthetic, labelled alert dataset.

The generator encodes a realistic prior: ~92% of events are benign noise, and
the six features correlate with "true incident" but with enough noise that the
problem is non-trivial — as a real SIEM stream would be.

Usage::

    python scripts/generate_data.py --n 5000 --out data/sample_alerts.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from triage.features import FEATURE_NAMES

# (archetype, base probability the alert is a true incident)
ARCHETYPES: list[tuple[str, float]] = [
    ("failed_logons", 0.08),
    ("scheduled_task", 0.05),
    ("new_domain", 0.10),
    ("ps_encoded", 0.55),
    ("port_scan", 0.30),
    ("lsass_access", 0.72),
    ("impossible_travel", 0.60),
    ("malware_sig", 0.80),
    ("data_spike", 0.45),
    ("admin_added", 0.50),
    ("dns_tunnel", 0.65),
    ("backup_job", 0.02),
]


def _clamp(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def make_alert(rng: np.random.Generator) -> dict[str, float]:
    """Sample one labelled alert row."""
    noisy = [a for a in ARCHETYPES if a[1] < 0.2]
    pool = noisy if rng.random() < 0.70 else ARCHETYPES  # bias toward benign noise
    _, bad = pool[int(rng.integers(0, len(pool)))]
    truth = 1 if rng.random() < bad else 0

    # Wide jitter and overlapping class means keep the problem non-trivial:
    # the classes are separable in aggregate but individual alerts are not,
    # which is what makes triage a real precision/recall trade-off.
    def jitter() -> float:
        return float((rng.random() - 0.5) * 0.55)

    return {
        "severity": _clamp((0.62 if truth else 0.42) + jitter()),
        "asset_crit": _clamp(0.30 + rng.random() * 0.60),
        "event_rate": _clamp((0.58 if truth else 0.38) + jitter()),
        "off_hours": 1.0 if rng.random() < (0.52 if truth else 0.34) else 0.0,
        "intel_hit": 1.0 if rng.random() < (0.42 if truth else 0.12) else 0.0,
        "user_risk": _clamp((0.56 if truth else 0.42) + jitter()),
        "label": float(truth),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5000, help="number of alerts")
    parser.add_argument("--out", default="data/sample_alerts.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [*FEATURE_NAMES, "label"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for _ in range(args.n):
            writer.writerow(make_alert(rng))
    print(f"wrote {args.n} alerts -> {out}")


if __name__ == "__main__":
    main()
