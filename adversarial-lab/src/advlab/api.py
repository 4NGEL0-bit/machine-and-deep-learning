"""FastAPI service: classify a shape image and run an evasion attack on it."""

from __future__ import annotations

import os

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from .model import MLP
from .pipeline import AdversarialPipeline
from .shapes import CLASSES, N

MODEL_PATH = os.environ.get("ADVLAB_MODEL_PATH", "models/standard.npz")

app = FastAPI(title="Adversarial Lab", version="1.0.0")
_pipeline: AdversarialPipeline | None = None


def _pipe() -> AdversarialPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = AdversarialPipeline(MLP.load(MODEL_PATH))
    return _pipeline


class ImageIn(BaseModel):
    image: list[float]

    @field_validator("image")
    @classmethod
    def _check(cls, v: list[float]) -> list[float]:
        if len(v) != N:
            raise ValueError(f"expected {N} pixel values")
        if any(not (0.0 <= x <= 1.0) for x in v):
            raise ValueError("pixels must be in [0, 1]")
        return v


class AttackIn(ImageIn):
    epsilon: float = 0.1
    method: str = "fgsm"

    @field_validator("epsilon")
    @classmethod
    def _eps(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("epsilon must be in [0, 1]")
        return v

    @field_validator("method")
    @classmethod
    def _method(cls, v: str) -> str:
        if v not in ("fgsm", "pgd"):
            raise ValueError("method must be 'fgsm' or 'pgd'")
        return v


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "classes": list(CLASSES), "pixels": N}


@app.post("/classify")
def classify(payload: ImageIn) -> dict[str, object]:
    v = _pipe().classify(np.array(payload.image))
    return {
        "predicted": v.predicted,
        "confidence": round(v.confidence, 4),
        "probabilities": [
            {"label": c.label, "probability": round(c.probability, 4)} for c in v.probabilities
        ],
    }


@app.post("/attack")
def attack(payload: AttackIn) -> dict[str, object]:
    r = _pipe().attack(np.array(payload.image), payload.epsilon, payload.method)
    return {
        "method": r.method,
        "epsilon": r.epsilon,
        "fooled": r.fooled,
        "original": {
            "predicted": r.original.predicted,
            "confidence": round(r.original.confidence, 4),
        },
        "adversarial": {
            "predicted": r.adversarial.predicted,
            "confidence": round(r.adversarial.confidence, 4),
        },
    }
