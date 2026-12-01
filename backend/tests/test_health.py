"""Health endpoint tests.

The frontend's connection pill reads ``/api/v1/health`` through the Vite proxy,
so both that route and the original ``/health`` must answer identically.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_healthy():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["version"]


def test_api_prefixed_health_matches_the_root_route():
    api_response = client.get("/api/v1/health")

    assert api_response.status_code == 200
    assert api_response.json() == client.get("/health").json()
