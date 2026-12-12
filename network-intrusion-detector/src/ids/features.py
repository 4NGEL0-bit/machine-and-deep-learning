"""Feature contract: a network connection reduced to eight numeric signals.

Features are normalised to ``[0, 1]`` and modelled on the classic KDD Cup
intrusion dataset. The five target classes are the KDD attack families plus
normal traffic. This module holds no model code — it is the boundary between
raw connection records and training / inference / explanation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: Canonical feature order. Everything downstream relies on it.
FEATURE_NAMES: tuple[str, ...] = (
    "duration",  # connection length
    "src_bytes",  # bytes sent by the source
    "dst_bytes",  # bytes sent by the destination
    "count",  # connections to the same host in the time window
    "srv_count",  # connections to the same service in the time window
    "serror_rate",  # fraction of connections with SYN errors
    "same_srv_rate",  # fraction of connections to the same service
    "dst_host_count",  # distinct hosts contacted
)

#: Target classes: normal traffic + the four KDD attack families.
CLASSES: tuple[str, ...] = ("normal", "dos", "probe", "r2l", "u2r")


@dataclass(frozen=True)
class Connection:
    """A single connection record, each field normalised to ``[0, 1]``."""

    duration: float
    src_bytes: float
    dst_bytes: float
    count: float
    srv_count: float
    serror_rate: float
    same_srv_rate: float
    dst_host_count: float

    def __post_init__(self) -> None:
        for name in FEATURE_NAMES:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"feature {name}={value!r} out of range [0, 1]")

    def to_vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]

    @classmethod
    def from_mapping(cls, data: Mapping[str, float]) -> Connection:
        missing = [name for name in FEATURE_NAMES if name not in data]
        if missing:
            raise ValueError(f"missing features: {', '.join(missing)}")
        return cls(**{name: float(data[name]) for name in FEATURE_NAMES})
