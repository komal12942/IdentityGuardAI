"""Tests for the experimental ONNX attack indicator.

Covers three guarantees:

* a missing model or ONNX Runtime never fails a screening (``unavailable``);
* the stored attack indicator is independent of ``Screening.result``,
  ``Screening.risk_score`` and the tampering assessment;
* when the exported model is present, the real graph scores an image.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai_modules import attack_indicator
from app.auth import get_current_user
from app.database import crud, models
from app.database.connection import Base, get_db
from app.routes.screening import router
from app.services import screening_service

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    REPO_ROOT / "ml_outputs/checkpoints/baseline_mobilenetv2_224/model.onnx"
)
SAMPLE_DOCUMENT = REPO_ROOT / "backend/sample_id.jpg"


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
    user = models.User(full_name="Test", email="a@example.com", hashed_password="x")
    setup.add(user)
    setup.commit()
    setup.refresh(user)
    user_id = user.id
    setup.close()

    def override_db():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user():
        return SimpleNamespace(id=user_id)

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user

    yield {"client": TestClient(app), "user_id": user_id, "Session": Session}

    engine.dispose()


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def make_document_image():
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 60), "SYNTHETIC SAMPLE ID CARD", fill="black")
    draw.text((40, 120), "Name: Test Person", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def upload(client, data, name="sample.jpg"):
    return client.post(
        "/api/v1/screenings",
        files={"file": (name, data, "image/jpeg")},
        data={"document_type": "Test ID"},
    )


def stub_ocr(monkeypatch):
    """Return a deterministic OCR result so these tests do not need Tesseract."""
    monkeypatch.setattr(
        screening_service,
        "process_document",
        lambda prepared: SimpleNamespace(
            status="no_text", ocr=None, fields=None, error=None
        ),
    )


def make_user(db, email):
    user = models.User(full_name="Test User", email=email, hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------
def test_missing_model_keeps_screening_completed(ctx, monkeypatch, tmp_path):
    stub_ocr(monkeypatch)
    monkeypatch.setenv("ML_MODEL_PATH", str(tmp_path / "does-not-exist.onnx"))

    response = upload(ctx["client"], make_document_image())

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "Completed"
    assert body["attack_indicator"]["status"] == "unavailable"
    assert body["attack_indicator"]["score"] is None
    assert body["attack_indicator"]["above_threshold"] is None
    assert body["notices"]["attack_indicator"]
    assert "Attack indicator unavailable" in (body["remarks"] or "")
    # The rest of the pipeline is untouched.
    assert body["ocr"] is not None
    assert body["tampering"]["assessment"]
    assert body["risk_score"] is None
    assert body["risk_assessment"] is not None
    assert body["risk_assessment"]["score"] is not None


def test_analysis_never_raises_for_unusable_model(tmp_path):
    result = attack_indicator.analyze_attack_indicator(
        b"not an image", model_path=str(tmp_path / "missing.onnx")
    )

    assert result.status == "unavailable"
    assert result.ok is False
    assert result.error is not None
    assert result.to_dict()["status"] == "unavailable"


def test_undecodable_image_reports_error(monkeypatch):
    pytest.importorskip("onnxruntime")
    if not MODEL_PATH.is_file():
        pytest.skip("Exported model is not present in this checkout")

    result = attack_indicator.analyze_attack_indicator(
        b"not an image", model_path=str(MODEL_PATH)
    )

    assert result.status == "error"
    assert result.score is None
    assert result.error is not None


# ---------------------------------------------------------------------------
# Independence and persistence
# ---------------------------------------------------------------------------
def test_above_threshold_indicator_does_not_change_screening(ctx, monkeypatch):
    def fake_analyze(data, model_path=None):
        return attack_indicator.AttackIndicatorResult(
            status="ok",
            score=0.99,
            threshold=0.764894,
            above_threshold=True,
            indicators={"score": 0.99, "above_threshold": True},
            model={"run_id": "test"},
        )

    stub_ocr(monkeypatch)
    monkeypatch.setattr(screening_service, "analyze_attack_indicator", fake_analyze)

    body = upload(ctx["client"], make_document_image()).json()

    assert body["status"] == "Completed"
    assert body["result"] == body["tampering"]["assessment"]
    assert body["risk_score"] is None
    assert body["risk_assessment"] is not None
    assert body["risk_assessment"]["score"] is not None
    assert body["attack_indicator"]["status"] == "ok"
    assert body["attack_indicator"]["above_threshold"] is True
    assert body["attack_indicator"]["score"] == 0.99


def test_attack_indicator_is_persisted_independently(db):
    user = make_user(db, "a@example.com")
    screening = crud.create_screening(db, user.id, "Document")
    crud.update_screening(
        db, screening.id, user.id, "Completed", result="no_significant_anomalies"
    )

    crud.save_attack_indicator(
        db,
        screening.id,
        user.id,
        status="ok",
        score=0.91,
        threshold=0.764894,
        above_threshold=True,
        details={"score": 0.91, "above_threshold": True},
    )

    results = crud.get_screening_results(db, screening.id, user.id)
    assert len(results["attack_indicators"]) == 1
    saved = results["attack_indicators"][0]
    assert saved.status == "ok"
    assert saved.score == 0.91
    assert saved.above_threshold is True
    assert saved.details == {"score": 0.91, "above_threshold": True}

    stored = crud.get_screening(db, screening.id, user.id)
    assert stored.result == "no_significant_anomalies"
    assert stored.risk_score is None


def test_attack_indicator_requires_owned_screening(db):
    owner = make_user(db, "owner@example.com")
    other = make_user(db, "other@example.com")
    screening = crud.create_screening(db, owner.id, "Document")

    with pytest.raises(ValueError):
        crud.save_attack_indicator(db, screening.id, other.id, status="ok", score=0.5)


def test_delete_removes_attack_indicator_rows(db):
    user = make_user(db, "a@example.com")
    screening = crud.create_screening(db, user.id, "Document")
    crud.save_attack_indicator(db, screening.id, user.id, status="ok", score=0.2)

    assert crud.delete_screening(db, screening.id, user.id) is True
    assert db.query(models.AttackIndicator).count() == 0


# ---------------------------------------------------------------------------
# Real model (skipped when the export is absent)
# ---------------------------------------------------------------------------
def test_real_model_scores_sample_document():
    pytest.importorskip("onnxruntime")
    if not MODEL_PATH.is_file() or not SAMPLE_DOCUMENT.is_file():
        pytest.skip("Exported model or sample document is not present")

    result = attack_indicator.analyze_attack_indicator(
        SAMPLE_DOCUMENT.read_bytes(), model_path=str(MODEL_PATH)
    )

    assert result.status == "ok"
    assert 0.0 <= result.score <= 1.0
    assert result.threshold == pytest.approx(
        attack_indicator.DEFAULT_THRESHOLD, abs=1e-6
    )
    assert result.above_threshold == (result.score >= result.threshold)
    assert result.model["preprocessing_version"] == "letterbox-v1"
    assert result.indicators["above_threshold"] == result.above_threshold
