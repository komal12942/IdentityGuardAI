"""API tests for the screening endpoints (in-memory DB, synthetic documents)."""

import io
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import get_current_user
from app.database import models
from app.database.connection import Base, get_db
from app.routes.screening import router

ASSESSMENTS = (
    "no_significant_anomalies",
    "potential_anomalies",
    "analysis_inconclusive",
)


@pytest.fixture()
def ctx():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    setup = Session()
    ids = []
    for email in ("a@example.com", "b@example.com"):
        user = models.User(full_name="Test", email=email, hashed_password="x")
        setup.add(user)
        setup.commit()
        setup.refresh(user)
        ids.append(user.id)
    setup.close()

    holder = {"user_id": ids[0]}

    def override_db():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user():
        return SimpleNamespace(id=holder["user_id"])

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user

    yield {
        "client": TestClient(app),
        "app": app,
        "holder": holder,
        "ids": ids,
    }

    engine.dispose()


def make_document_image():
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 60), "SYNTHETIC SAMPLE ID CARD", fill="black")
    draw.text((40, 120), "Name: Test Person", fill="black")
    draw.text((40, 180), "DOB: 01/01/1990", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def upload(client, data, name="sample.jpg"):
    return client.post(
        "/api/v1/screenings",
        files={"file": (name, data, "image/jpeg")},
        data={"document_type": "Test ID"},
    )


def test_requires_authentication(ctx):
    ctx["app"].dependency_overrides.pop(get_current_user)

    response = upload(ctx["client"], make_document_image())

    assert response.status_code == 401


def test_successful_screening_is_saved_and_listed(ctx):
    client = ctx["client"]

    response = upload(client, make_document_image())

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "Completed"
    assert body["file_name"] == "sample.jpg"
    assert body["document_type"] == "Test ID"
    assert body["ocr"] is not None
    assert body["tampering"]["assessment"] in ASSESSMENTS
    assert body["risk_score"] is None
    assert body["risk_assessment"] is None
    assert body["notices"]["risk"]

    history = client.get("/api/v1/screenings").json()
    assert len(history) == 1
    assert history[0]["id"] == body["id"]

    detail = client.get(f"/api/v1/screenings/{body['id']}")
    assert detail.status_code == 200
    assert detail.json()["tampering"]["assessment"] == body["tampering"]["assessment"]

    stats = client.get("/api/v1/screenings/stats").json()
    assert stats["total"] == 1
    assert stats["completed"] == 1


def test_other_user_cannot_access_screening(ctx):
    client = ctx["client"]
    screening_id = upload(client, make_document_image()).json()["id"]

    ctx["holder"]["user_id"] = ctx["ids"][1]

    assert client.get(f"/api/v1/screenings/{screening_id}").status_code == 404
    assert client.get("/api/v1/screenings").json() == []
    assert client.get("/api/v1/screenings/stats").json()["total"] == 0


def test_oversized_file_is_rejected(ctx):
    response = upload(ctx["client"], b"0" * (10 * 1024 * 1024 + 1))

    assert response.status_code == 413
    assert ctx["client"].get("/api/v1/screenings").json() == []


def test_empty_file_is_rejected(ctx):
    response = upload(ctx["client"], b"")

    assert response.status_code == 400


def test_invalid_image_returns_error_and_records_failure(ctx):
    client = ctx["client"]

    response = upload(client, b"this is not an image", name="fake.jpg")

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)

    history = client.get("/api/v1/screenings").json()
    assert len(history) == 1
    assert history[0]["status"] == "Failed"

    stats = client.get("/api/v1/screenings/stats").json()
    assert stats["failed"] == 1