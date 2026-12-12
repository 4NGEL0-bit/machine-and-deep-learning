"""Feature extraction: turn a raw security alert into a numeric vector.

Six features, each normalised to ``[0, 1]`` so a linear model weighs them on
comparable scales. This module is the contract between raw alerts and everything
downstream (training, inference, explanation) — it holds no model code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: Canonical feature order. Everything downstream relies on this ordering.
FEATURE_NAMES: tuple[str, ...] = (
    "severity",  # the detection rule's own score
    "asset_crit",  # criticality of the affected asset (crown jewel vs test box)
    "event_rate",  # burst intensity — bursts beat singletons
    "off_hours",  # binary: fired outside business hours
    "intel_hit",  # binary: matched a threat-intel indicator
    "user_risk",  # risk of the associated account (privileged / flagged)
)


@dataclass(frozen=True)
class Alert:
    """A single alert, already normalised to ``[0, 1]`` per field.

    ``off_hours`` and ``intel_hit`` are binary (0.0 or 1.0); the rest are
    continuous. Construction validates ranges so bad input fails loudly here
    rather than silently skewing a prediction.
    """

    severity: float
    asset_crit: float
    event_rate: float
    off_hours: float
    intel_hit: float
    user_risk: float

    def __post_init__(self) -> None:
        for name in FEATURE_NAMES:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"feature {name}={value!r} out of range [0, 1]")

    def to_vector(self) -> list[float]:
        """Return the features in canonical order."""
        return [getattr(self, name) for name in FEATURE_NAMES]

    @classmethod
    def from_mapping(cls, data: Mapping[str, float]) -> Alert:
        """Build an :class:`Alert` from a dict, requiring every feature."""
        missing = [name for name in FEATURE_NAMES if name not in data]
        if missing:
            raise ValueError(f"missing features: {', '.join(missing)}")
        return cls(**{name: float(data[name]) for name in FEATURE_NAMES})
