"""FastAPI inference service.

Endpoints
---------
``GET  /health``  liveness probe for orchestration (compose, k8s).
``POST /triage``  score one alert and return the decision + the feature
                  contributions behind it.

The model artifact path comes from ``TRIAGE_MODEL_PATH`` (default
``models/triage.npz``) so the same image runs in dev, CI and production.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import FEATURE_NAMES
from .model import TriageModel
from .pipeline import TriagePipeline

app = FastAPI(title="Alert Triage Engine", version="1.0.0")
_pipeline: TriagePipeline | None = None


def _model_path() -> Path:
    return Path(os.getenv("TRIAGE_MODEL_PATH", "models/triage.npz"))


def get_pipeline() -> TriagePipeline:
    """Lazily load the model once and cache the pipeline."""
    global _pipeline
    if _pipeline is None:
        path = _model_path()
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"model artifact not found at {path}; run scripts/train.py",
            )
        _pipeline = TriagePipeline(TriageModel.load(path))
    return _pipeline


class AlertIn(BaseModel):
    """Request body — every feature required and bounded to [0, 1]."""

    severity: float = Field(ge=0, le=1)
    asset_crit: float = Field(ge=0, le=1)
    event_rate: float = Field(ge=0, le=1)
    off_hours: float = Field(ge=0, le=1)
    intel_hit: float = Field(ge=0, le=1)
    user_risk: float = Field(ge=0, le=1)


class ContributionOut(BaseModel):
    feature: str
    value: float
    contribution: float


class TriageOut(BaseModel):
    score: float
    action: str
    threshold: float
    contributions: list[ContributionOut]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": _model_path().exists(),
        "features": list(FEATURE_NAMES),
    }


@app.post("/triage", response_model=TriageOut)
def triage(alert: AlertIn) -> TriageOut:
    result = get_pipeline().triage(alert.model_dump())
    return TriageOut(
        score=result.score,
        action=result.action,
        threshold=result.threshold,
        contributions=[ContributionOut(**vars(c)) for c in result.contributions],
    )
