"""Tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ids.features import CLASSES
from ids.model import IDSModel


@pytest.fixture
def client(trained_model: IDSModel, tmp_path, monkeypatch) -> TestClient:
    path = tmp_path / "ids.npz"
    trained_model.save(path)
    monkeypatch.setenv("IDS_MODEL_PATH", str(path))
    import ids.api as api

    api._pipeline = None
    return TestClient(api.app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["classes"] == list(CLASSES)


def test_classify(client: TestClient) -> None:
    response = client.post(
        "/classify",
        json={
            "duration": 0.05,
            "src_bytes": 0.1,
            "dst_bytes": 0.05,
            "count": 0.92,
            "srv_count": 0.88,
            "serror_rate": 0.82,
            "same_srv_rate": 0.85,
            "dst_host_count": 0.85,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted"] in list(CLASSES)
    assert len(body["probabilities"]) == len(CLASSES)
    assert len(body["importances"]) == 8


def test_validation(client: TestClient) -> None:
    response = client.post(
        "/classify",
        json={
            "duration": 5.0,  # invalid
            "src_bytes": 0.1,
            "dst_bytes": 0.05,
            "count": 0.5,
            "srv_count": 0.5,
            "serror_rate": 0.1,
            "same_srv_rate": 0.5,
            "dst_host_count": 0.5,
        },
    )
    assert response.status_code == 422
