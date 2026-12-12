"""FastAPI inference service for the DGA detector."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from .features import CLASSES, MAXLEN, valid_domain
from .model import CharLSTM
from .pipeline import DGAPipeline

MODEL_PATH = os.environ.get("DGADETECT_MODEL_PATH", "models/dgadetect.npz")

app = FastAPI(title="DGA Detector", version="1.0.0")
_pipeline: DGAPipeline | None = None


@lru_cache(maxsize=1)
def _load() -> DGAPipeline:
    return DGAPipeline(CharLSTM.load(MODEL_PATH))


def _pipe() -> DGAPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = _load()
    return _pipeline


class DomainIn(BaseModel):
    domain: str

    @field_validator("domain")
    @classmethod
    def _check(cls, v: str) -> str:
        if not valid_domain(v):
            raise ValueError("domain must be non-empty, contain a dot, and be at most 45 chars")
        return v


class CharScoreOut(BaseModel):
    char: str
    score: float


class VerdictOut(BaseModel):
    domain: str
    predicted: str
    confidence: float
    probability_dga: float
    trajectory: list[CharScoreOut]


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "classes": list(CLASSES), "maxlen": MAXLEN}


@app.post("/classify", response_model=VerdictOut)
def classify(payload: DomainIn) -> VerdictOut:
    v = _pipe().classify(payload.domain)
    return VerdictOut(
        domain=v.domain,
        predicted=v.predicted,
        confidence=round(v.confidence, 4),
        probability_dga=round(v.explanation.probability, 4),
        trajectory=[
            CharScoreOut(char=c.char, score=round(c.score, 4)) for c in v.explanation.trajectory
        ],
    )
