"""
API integration tests.

Spin up the FastAPI app against an isolated in-memory SQLite database (so tests
never touch the real ``fall_detection.db``) and exercise the incident, session,
alert-config, and analytics endpoints end to end.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def client():
    # Build a fresh in-memory DB and override the app's get_db dependency.
    from database import models, db as db_module

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    models.Base.metadata.create_all(bind=engine)

    # Seed a default AlertConfig + one session so endpoints have data.
    seed = TestingSessionLocal()
    seed.add(models.AlertConfig())
    seed.add(models.Session(status="active", model_used="random_forest"))
    seed.commit()
    seed.close()

    def override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    # Import the app and patch both init_db (so lifespan doesn't hit real DB)
    # and the get_db dependency.
    from api import main as api_main

    api_main.init_db = lambda: None
    api_main.app.dependency_overrides[db_module.get_db] = override_get_db

    with TestClient(api_main.app) as c:
        yield c

    api_main.app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_create_and_list_incident(client):
    payload = {"confidence": 87.5, "duration": 1.2, "session_id": 1}
    r = client.post("/incidents", json=payload)
    assert r.status_code == 201
    body = r.json()
    assert body["confidence"] == 87.5
    assert body["session_id"] == 1

    listing = client.get("/incidents").json()
    assert len(listing) == 1
    assert listing[0]["id"] == body["id"]


def test_incident_requires_valid_session(client):
    r = client.post("/incidents", json={"confidence": 50, "session_id": 999})
    assert r.status_code == 404


def test_incident_confidence_validation(client):
    r = client.post("/incidents", json={"confidence": 150, "session_id": 1})
    assert r.status_code == 422  # > 100 rejected by schema


def test_get_and_update_alert_config(client):
    cfg = client.get("/alerts/config").json()
    assert cfg["active_model"] == "random_forest"

    r = client.patch("/alerts/config", json={"confidence_threshold": 75.0,
                                             "active_model": "gru"})
    assert r.status_code == 200
    updated = r.json()
    assert updated["confidence_threshold"] == 75.0
    assert updated["active_model"] == "gru"


def test_reject_unknown_model(client):
    r = client.patch("/alerts/config", json={"active_model": "magic"})
    assert r.status_code == 422


def test_analytics_summary(client):
    client.post("/incidents", json={"confidence": 80, "session_id": 1})
    client.post("/incidents", json={"confidence": 60, "session_id": 1})
    summary = client.get("/analytics/summary").json()
    assert summary["total_incidents"] == 2
    assert summary["incidents_today"] == 2
    assert summary["per_model"]["random_forest"] == 2


def test_sessions_listing(client):
    sessions = client.get("/sessions").json()
    assert len(sessions) >= 1
    assert sessions[0]["model_used"] == "random_forest"
