"""Persistence test: results must survive a new database connection.

OCR is stubbed so the test is deterministic on machines without Tesseract; the
tampering analysis and the real ONNX attack indicator still run.
"""

import io
from types import SimpleNamespace

from PIL import Image, ImageDraw
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.database import models
from app.database.connection import Base
from app.services import screening_service
from app.services.screening_service import (
    get_screening_detail,
    run_document_screening,
)


class _Fields:
    def to_dict(self):
        return {
            "fields": {
                "name": {
                    "name": "name",
                    "value": "TEST PERSON",
                    "raw_value": "TEST PERSON",
                    "confidence": 0.91,
                    "method": "label",
                    "label": "Full Name",
                    "line_index": 1,
                    "warnings": [],
                    "metadata": {},
                }
            },
            "missing": ["date_of_birth"],
            "unassigned_dates": [],
            "warnings": [],
        }


class _OCRText:
    raw_text = "SYNTHETIC SAMPLE ID CARD\nName: Test Person"
    mean_confidence = 82.5


def fake_ocr_result():
    return SimpleNamespace(
        status="ok",
        ocr=_OCRText(),
        fields=_Fields(),
        error=None,
    )


def make_document_image():
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 60), "SYNTHETIC SAMPLE ID CARD", fill="black")
    draw.text((40, 120), "Name: Test Person", fill="black")
    draw.text((40, 180), "DOB: 01/01/1990", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def open_session(path):
    engine = create_engine(
        f"sqlite:///{path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine)


def test_results_survive_a_new_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(
        screening_service,
        "process_document",
        lambda prepared: fake_ocr_result(),
    )

    db_path = tmp_path / "screening.db"

    engine, Session = open_session(db_path)
    session = Session()

    user = models.User(
        full_name="Persistence Test",
        email="persist@example.com",
        hashed_password="x",
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    user_id = user.id

    detail = run_document_screening(
        session,
        user_id,
        "sample.jpg",
        "image/jpeg",
        make_document_image(),
        "Test ID",
    )

    screening_id = detail["id"]

    assert tabling_screening_status(detail) == "Completed"
    assert detail["ocr"]["extracted_fields"]["fields"]["name"]["value"] == "TEST PERSON"
    assert detail["attack_indicator"]["status"] == "ok"
    assert detail["risk_assessment"] is not None
    assert detail["risk_score"] is None  # never set by the AI modules

    session.close()
    engine.dispose()

    # Re-open the same file with a brand-new engine: this is what a restart does.
    engine2, Session2 = open_session(db_path)
    session2 = Session2()

    reloaded = get_screening_detail(session2, screening_id, user_id)

    assert reloaded is not None
    assert reloaded["attack_indicator"]["score"] == detail["attack_indicator"]["score"]
    assert reloaded["risk_assessment"]["level"] == detail["risk_assessment"]["level"]
    assert reloaded["risk_assessment"]["components"]
    assert session2.execute(
        text("select count(*) from attack_indicators")
    ).scalar() == 1
    assert session2.execute(
        text("select count(*) from risk_assessments")
    ).scalar() == 1
    assert session2.execute(text("select count(*) from ocr_results")).scalar() == 1

    from app.database import crud

    assert crud.delete_screening(session2, screening_id, user_id) is True
    assert session2.execute(
        text("select count(*) from attack_indicators")
    ).scalar() == 0
    assert session2.execute(
        text("select count(*) from risk_assessments")
    ).scalar() == 0

    session2.close()
    engine2.dispose()


def tabling_screening_status(detail):
    return detail["status"]
