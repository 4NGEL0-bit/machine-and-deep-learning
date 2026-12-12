"""FastAPI inference service for the phishing-URL detector."""

from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from .features import CLASSES, valid_url
from .model import NaiveBayes
from .pipeline import PhishPipeline

MODEL_PATH = os.environ.get("PHISHDETECT_MODEL_PATH", "models/phishdetect.npz")

app = FastAPI(title="Phish Detector", version="1.0.0")
_pipeline: PhishPipeline | None = None


def _pipe() -> PhishPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = PhishPipeline(NaiveBayes.load(MODEL_PATH))
    return _pipeline


class UrlIn(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def _check(cls, v: str) -> str:
        if not valid_url(v):
            raise ValueError("url must contain a host with a dot")
        return v


class TokenOut(BaseModel):
    token: str
    contribution: float


class VerdictOut(BaseModel):
    url: str
    predicted: str
    confidence: float
    probability_phish: float
    tokens: list[TokenOut]


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "classes": list(CLASSES)}


@app.post("/classify", response_model=VerdictOut)
def classify(payload: UrlIn) -> VerdictOut:
    v = _pipe().classify(payload.url)
    return VerdictOut(
        url=v.url,
        predicted=v.predicted,
        confidence=round(v.confidence, 4),
        probability_phish=round(v.explanation.probability, 4),
        tokens=[
            TokenOut(token=t.token, contribution=round(t.contribution, 4))
            for t in v.explanation.tokens
        ],
    )
