"""Tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dgadetect.features import CLASSES
from dgadetect.model import CharLSTM


@pytest.fixture
def client(trained_model: CharLSTM, tmp_path, monkeypatch) -> TestClient:
    path = tmp_path / "dgadetect.npz"
    trained_model.save(path)
    monkeypatch.setenv("DGADETECT_MODEL_PATH", str(path))
    import dgadetect.api as api

    api._pipeline = None
    api._load.cache_clear()
    return TestClient(api.app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == list(CLASSES)


def test_classify(client: TestClient) -> None:
    r = client.post("/classify", json={"domain": "example.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted"] in list(CLASSES)
    assert len(body["trajectory"]) > 0


def test_validation_empty(client: TestClient) -> None:
    assert client.post("/classify", json={"domain": ""}).status_code == 422


def test_validation_nodot(client: TestClient) -> None:
    assert client.post("/classify", json={"domain": "nodot"}).status_code == 422
