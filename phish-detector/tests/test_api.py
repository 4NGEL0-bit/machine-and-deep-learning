"""Tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from phishdetect.features import CLASSES
from phishdetect.model import NaiveBayes


@pytest.fixture
def client(trained_model: NaiveBayes, tmp_path, monkeypatch) -> TestClient:
    path = tmp_path / "phishdetect.npz"
    trained_model.save(path)
    monkeypatch.setenv("PHISHDETECT_MODEL_PATH", str(path))
    import phishdetect.api as api

    api._pipeline = None
    return TestClient(api.app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == list(CLASSES)


def test_classify(client: TestClient) -> None:
    r = client.post("/classify", json={"url": "secure-login.top/confirm"})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted"] in list(CLASSES)
    assert len(body["tokens"]) > 0


def test_validation(client: TestClient) -> None:
    assert client.post("/classify", json={"url": "nodot"}).status_code == 422
