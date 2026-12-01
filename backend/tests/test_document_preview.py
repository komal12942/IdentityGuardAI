"""A screening record must preview the image it was created with.

The gallery fix earlier made sample files load; this module covers the other
half: the *record -> file* association. Every uploaded original is stored next
to its document row, the detail payload links the record to its own preview
endpoint, and no file name is ever used to pick an image.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import get_current_user
from app.database import models
from app.database.connection import Base, get_db
from app.routes.screening import router
from app.services.document_store import upload_root

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_documents"
CLEAN_SAMPLE = SAMPLE_DIR / "synthetic_id_clean.jpg"
PHONE_SAMPLE = SAMPLE_DIR / "synthetic_id_phone.jpg"


@pytest.fixture()
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("IDENTITYGUARD_UPLOAD_DIR", str(tmp_path / "uploads"))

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
    for email in ("preview-a@example.com", "preview-b@example.com"):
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
        "holder": holder,
        "ids": ids,
        "session_factory": Session,
        "tmp_path": tmp_path,
    }

    shutil.rmtree(tmp_path / "uploads", ignore_errors=True)


def upload(client, sample, file_name=None):
    data = sample.read_bytes()

    return client.post(
        "/api/v1/screenings",
        files={"file": (file_name or sample.name, data, "image/jpeg")},
        data={"document_type": "Identity Card"},
    )


def test_stored_uploads_live_under_the_configured_root(ctx):
    response = upload(ctx["client"], CLEAN_SAMPLE)

    assert response.status_code == 201
    root = upload_root()

    assert root == ctx["tmp_path"] / "uploads"
    assert root.is_dir()
    assert any(root.rglob("original.jpg"))


def test_each_record_previews_the_image_it_was_created_with(ctx):
    client = ctx["client"]

    first = upload(client, CLEAN_SAMPLE).json()
    second = upload(client, PHONE_SAMPLE).json()

    assert first["id"] != second["id"]
    assert first["preview_url"] == f"/api/v1/screenings/{first['id']}/document"
    assert second["preview_url"] == f"/api/v1/screenings/{second['id']}/document"

    first_preview = client.get(first["preview_url"])
    second_preview = client.get(second["preview_url"])

    assert first_preview.status_code == 200
    assert second_preview.status_code == 200
    assert first_preview.content == CLEAN_SAMPLE.read_bytes()
    assert second_preview.content == PHONE_SAMPLE.read_bytes()
    # The two records must not share one stored file.
    assert first["document_id"] != second["document_id"]


def test_preview_uses_the_uploaded_bytes_not_the_file_name(ctx):
    client = ctx["client"]

    # Same bytes as the clean card, deliberately given the phone sample's name.
    detail = upload(client, CLEAN_SAMPLE, "synthetic_id_phone.jpg").json()

    assert detail["file_name"] == "synthetic_id_phone.jpg"
    assert client.get(detail["preview_url"]).content == CLEAN_SAMPLE.read_bytes()


def test_history_rows_link_their_own_preview(ctx):
    client = ctx["client"]

    clean = upload(client, CLEAN_SAMPLE).json()
    phone = upload(client, PHONE_SAMPLE).json()

    history = client.get("/api/v1/screenings").json()
    by_id = {row["id"]: row for row in history}

    assert by_id[clean["id"]]["preview_url"] == clean["preview_url"]
    assert by_id[phone["id"]]["preview_url"] == phone["preview_url"]
    assert by_id[clean["id"]]["file_name"] == CLEAN_SAMPLE.name
    assert by_id[phone["id"]]["file_name"] == PHONE_SAMPLE.name


def test_preview_is_inline_and_not_sniffed(ctx):
    client = ctx["client"]
    detail = upload(client, CLEAN_SAMPLE).json()

    response = client.get(detail["preview_url"])

    assert response.headers["content-type"].startswith("image/")
    assert response.headers["content-disposition"].startswith("inline")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_another_user_cannot_read_a_record_preview(ctx):
    client = ctx["client"]
    detail = upload(client, CLEAN_SAMPLE).json()

    ctx["holder"]["user_id"] = ctx["ids"][1]
    try:
        assert client.get(detail["preview_url"]).status_code == 404
        assert client.get(f"/api/v1/screenings/{detail['id']}").status_code == 404
    finally:
        ctx["holder"]["user_id"] = ctx["ids"][0]


def test_deleting_a_record_removes_its_stored_image(ctx):
    client = ctx["client"]
    detail = upload(client, PHONE_SAMPLE).json()

    assert client.get(detail["preview_url"]).status_code == 200
    assert client.delete(f"/api/v1/screenings/{detail['id']}").status_code == 200

    assert client.get(detail["preview_url"]).status_code == 404
    assert not any(upload_root().rglob("original.jpg"))


def test_record_without_a_stored_image_has_no_preview_url(ctx):
    session = ctx["session_factory"]()
    try:
        document = models.Document(
            user_id=ctx["ids"][0],
            file_name="legacy_upload.jpg",
            file_type="image/jpeg",
            file_size=1234,
            document_type="Identity Document",
        )
        session.add(document)
        session.commit()
        session.refresh(document)
        document_id = document.id

        screening = models.Screening(
            user_id=ctx["ids"][0],
            document_id=document_id,
            screening_type="Document",
            status="Completed",
        )
        session.add(screening)
        session.commit()
        session.refresh(screening)
        screening_id = screening.id
    finally:
        session.close()

    client = ctx["client"]
    detail = client.get(f"/api/v1/screenings/{screening_id}").json()

    assert detail["document_id"] == document_id
    assert detail["preview_url"] is None
    assert client.get(f"/api/v1/screenings/{screening_id}/document").status_code == 404
