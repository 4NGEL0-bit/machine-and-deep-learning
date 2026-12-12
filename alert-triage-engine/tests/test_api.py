"""Tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from triage.model import TriageModel


@pytest.fixture
def client(trained_model: TriageModel, tmp_path, monkeypatch) -> TestClient:
    path = tmp_path / "triage.npz"
    trained_model.save(path)
    monkeypatch.setenv("TRIAGE_MODEL_PATH", str(path))
    import triage.api as api

    api._pipeline = None  # reset the cached pipeline for isolation
    return TestClient(api.app)


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_triage_returns_decision(client: TestClient) -> None:
    response = client.post(
        "/triage",
        json={
            "severity": 0.9,
            "asset_crit": 0.8,
            "event_rate": 0.9,
            "off_hours": 1,
            "intel_hit": 1,
            "user_risk": 0.9,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["action"] in ("escalate", "auto_close")
    assert len(body["contributions"]) == 6


def test_triage_rejects_out_of_range(client: TestClient) -> None:
    response = client.post(
        "/triage",
        json={
            "severity": 2.0,  # invalid
            "asset_crit": 0.5,
            "event_rate": 0.5,
            "off_hours": 0,
            "intel_hit": 0,
            "user_risk": 0.5,
        },
    )
    assert response.status_code == 422
