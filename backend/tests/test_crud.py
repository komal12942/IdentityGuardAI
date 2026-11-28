"""Tests for app.database.crud using an isolated in-memory SQLite database."""

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import Base
from app.database import models, crud


@pytest.fixture()
def db():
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
    session = sessionmaker(bind=engine)()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def make_user(db, email):
    user = models.User(
        full_name="Test User",
        email=email,
        hashed_password="x",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_tampering_analysis_saved_and_returned(db):
    user = make_user(db, "a@example.com")
    screening = crud.create_screening(db, user.id, "Document")

    crud.save_tampering_analysis(
        db,
        screening.id,
        user.id,
        assessment="potential_anomalies",
        indicators={"ela": 0.4},
        details={"ela": {"applicable": True}},
    )

    results = crud.get_screening_results(db, screening.id, user.id)
    assert len(results["tampering_analyses"]) == 1
    saved = results["tampering_analyses"][0]
    assert saved.assessment == "potential_anomalies"
    assert saved.indicators == {"ela": 0.4}
    assert saved.details == {"ela": {"applicable": True}}


def test_cannot_save_tampering_for_other_users_screening(db):
    owner = make_user(db, "owner@example.com")
    other = make_user(db, "other@example.com")
    screening = crud.create_screening(db, owner.id, "Document")

    with pytest.raises(ValueError):
        crud.save_tampering_analysis(
            db, screening.id, other.id, assessment="x"
        )


def test_other_user_cannot_read_screening(db):
    owner = make_user(db, "owner@example.com")
    other = make_user(db, "other@example.com")
    screening = crud.create_screening(db, owner.id, "Document")

    assert crud.get_screening(db, screening.id, other.id) is None
    assert crud.get_screening_results(db, screening.id, other.id) is None
    assert crud.get_screening_history(db, other.id) == []


def test_stats_empty_user(db):
    user = make_user(db, "a@example.com")

    stats = crud.get_screening_stats(db, user.id)

    assert stats == {
        "total": 0,
        "completed": 0,
        "failed": 0,
        "pending": 0,
        "potential_anomalies": 0,
        "average_risk_score": None,
    }


def test_stats_counts_and_isolation(db):
    user = make_user(db, "a@example.com")
    other = make_user(db, "b@example.com")

    done = crud.create_screening(db, user.id, "Document")
    crud.update_screening(
        db, done.id, user.id, "Completed", risk_score=40.0
    )
    crud.save_tampering_analysis(
        db, done.id, user.id, assessment="potential_anomalies"
    )

    failed = crud.create_screening(db, user.id, "Document")
    crud.update_screening(db, failed.id, user.id, "Failed")

    crud.create_screening(db, user.id, "Document")  # stays Pending

    foreign = crud.create_screening(db, other.id, "Document")
    crud.update_screening(
        db, foreign.id, other.id, "Completed", risk_score=90.0
    )

    stats = crud.get_screening_stats(db, user.id)

    assert stats["total"] == 3
    assert stats["completed"] == 1
    assert stats["failed"] == 1
    assert stats["pending"] == 1
    assert stats["potential_anomalies"] == 1
    assert stats["average_risk_score"] == 40.0


def test_delete_removes_tampering_rows(db):
    user = make_user(db, "a@example.com")
    screening = crud.create_screening(db, user.id, "Document")
    crud.save_tampering_analysis(
        db, screening.id, user.id, assessment="analysis_inconclusive"
    )

    assert crud.delete_screening(db, screening.id, user.id) is True
    assert db.query(models.TamperingAnalysis).count() == 0
    assert crud.get_screening(db, screening.id, user.id) is None


def test_delete_other_users_screening_is_refused(db):
    owner = make_user(db, "owner@example.com")
    other = make_user(db, "other@example.com")
    screening = crud.create_screening(db, owner.id, "Document")

    assert crud.delete_screening(db, screening.id, other.id) is False
    assert crud.get_screening(db, screening.id, owner.id) is not None