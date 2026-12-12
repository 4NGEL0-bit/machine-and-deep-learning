"""Tests for the FastAPI service."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from advlab.model import MLP
from advlab.shapes import CLASSES, N, gen_image


@pytest.fixture
def client(trained_model: MLP, tmp_path, monkeypatch) -> TestClient:
    path = tmp_path / "standard.npz"
    trained_model.save(path)
    monkeypatch.setenv("ADVLAB_MODEL_PATH", str(path))
    import advlab.api as api

    api._pipeline = None
    return TestClient(api.app)


def _img() -> list[float]:
    return gen_image(2, np.random.default_rng(0)).tolist()


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == list(CLASSES)


def test_classify(client: TestClient) -> None:
    r = client.post("/classify", json={"image": _img()})
    assert r.status_code == 200
    assert r.json()["predicted"] in list(CLASSES)


def test_attack(client: TestClient) -> None:
    r = client.post("/attack", json={"image": _img(), "epsilon": 0.2, "method": "pgd"})
    assert r.status_code == 200
    assert "fooled" in r.json()


def test_validation_length(client: TestClient) -> None:
    assert client.post("/classify", json={"image": [0.0] * 10}).status_code == 422


def test_validation_method(client: TestClient) -> None:
    body = {"image": [0.0] * N, "method": "bogus"}
    assert client.post("/attack", json=body).status_code == 422
