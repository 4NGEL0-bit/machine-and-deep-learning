"""FastAPI inference service.

``GET  /health``   liveness probe + the class set the model was trained on.
``POST /classify`` classify one connection → predicted family, the full
                   probability distribution, and global feature importances.

The model artifact path comes from ``IDS_MODEL_PATH`` (default
``models/ids.npz``) so the same image runs in dev, CI and production.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import CLASSES, FEATURE_NAMES
from .model import IDSModel
from .pipeline import IDSPipeline

app = FastAPI(title="Network Intrusion Detector", version="1.0.0")
_pipeline: IDSPipeline | None = None


def _model_path() -> Path:
    return Path(os.getenv("IDS_MODEL_PATH", "models/ids.npz"))


def get_pipeline() -> IDSPipeline:
    global _pipeline
    if _pipeline is None:
        path = _model_path()
        if not path.exists():
            raise HTTPException(503, f"model artifact not found at {path}; run scripts/train.py")
        _pipeline = IDSPipeline(IDSModel.load(path))
    return _pipeline


class ConnectionIn(BaseModel):
    duration: float = Field(ge=0, le=1)
    src_bytes: float = Field(ge=0, le=1)
    dst_bytes: float = Field(ge=0, le=1)
    count: float = Field(ge=0, le=1)
    srv_count: float = Field(ge=0, le=1)
    serror_rate: float = Field(ge=0, le=1)
    same_srv_rate: float = Field(ge=0, le=1)
    dst_host_count: float = Field(ge=0, le=1)


class ClassProbOut(BaseModel):
    label: str
    probability: float


class ImportanceOut(BaseModel):
    feature: str
    importance: float


class VerdictOut(BaseModel):
    predicted: str
    confidence: float
    is_attack: bool
    probabilities: list[ClassProbOut]
    importances: list[ImportanceOut]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": _model_path().exists(),
        "classes": list(CLASSES),
        "features": list(FEATURE_NAMES),
    }


@app.post("/classify", response_model=VerdictOut)
def classify(connection: ConnectionIn) -> VerdictOut:
    verdict = get_pipeline().classify(connection.model_dump())
    exp = verdict.explanation
    return VerdictOut(
        predicted=verdict.predicted,
        confidence=verdict.confidence,
        is_attack=verdict.is_attack,
        probabilities=[ClassProbOut(**vars(p)) for p in exp.probabilities],
        importances=[ImportanceOut(**vars(f)) for f in exp.importances],
    )
