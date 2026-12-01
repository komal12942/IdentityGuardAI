"""Read-only aggregates for the dashboard and the history list.

Every number returned here is computed from rows the user owns in the SQLite
database. Nothing is hardcoded and nothing is estimated.
"""

from typing import Dict, Iterable, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.models import (
    AttackIndicator,
    RiskAssessment,
    Screening,
    TamperingAnalysis,
)


def review_levels_for_screenings(
    db: Session,
    screening_ids: Iterable[int],
) -> Dict[int, Dict[str, Optional[object]]]:
    """Map screening id -> stored review assessment summary."""
    ids = [int(item) for item in screening_ids]

    if not ids:
        return {}

    rows = (
        db.query(
            RiskAssessment.screening_id,
            RiskAssessment.risk_level,
            RiskAssessment.risk_score,
        )
        .filter(RiskAssessment.screening_id.in_(ids))
        .all()
    )

    return {
        screening_id: {"review_level": level, "review_score": score}
        for screening_id, level, score in rows
    }


def screening_stats(db: Session, user_id: int) -> Dict[str, object]:
    """Dashboard statistics for one user, all derived from stored rows."""
    status_rows = (
        db.query(Screening.status, func.count(Screening.id))
        .filter(Screening.user_id == user_id)
        .group_by(Screening.status)
        .all()
    )

    by_status = {status: count for status, count in status_rows}

    potential_anomalies = (
        db.query(func.count(func.distinct(Screening.id)))
        .join(
            TamperingAnalysis,
            TamperingAnalysis.screening_id == Screening.id,
        )
        .filter(
            Screening.user_id == user_id,
            TamperingAnalysis.assessment == "potential_anomalies",
        )
        .scalar()
    ) or 0

    level_rows = (
        db.query(RiskAssessment.risk_level, func.count(RiskAssessment.id))
        .join(Screening, Screening.id == RiskAssessment.screening_id)
        .filter(Screening.user_id == user_id)
        .group_by(RiskAssessment.risk_level)
        .all()
    )

    review_by_level = {level: count for level, count in level_rows}

    attack_above = (
        db.query(func.count(func.distinct(AttackIndicator.id)))
        .join(Screening, Screening.id == AttackIndicator.screening_id)
        .filter(
            Screening.user_id == user_id,
            AttackIndicator.above_threshold.is_(True),
        )
        .scalar()
    ) or 0

    attack_available = (
        db.query(func.count(func.distinct(AttackIndicator.id)))
        .join(Screening, Screening.id == AttackIndicator.screening_id)
        .filter(
            Screening.user_id == user_id,
            AttackIndicator.status == "ok",
        )
        .scalar()
    ) or 0

    average_review = (
        db.query(func.avg(RiskAssessment.risk_score))
        .join(Screening, Screening.id == RiskAssessment.screening_id)
        .filter(
            Screening.user_id == user_id,
            RiskAssessment.risk_score.isnot(None),
        )
        .scalar()
    )

    last_screening = (
        db.query(func.max(Screening.created_at))
        .filter(Screening.user_id == user_id)
        .scalar()
    )

    average_screening_risk = (
        db.query(func.avg(Screening.risk_score))
        .filter(
            Screening.user_id == user_id,
            Screening.risk_score.isnot(None),
        )
        .scalar()
    )

    return {
        "total": sum(by_status.values()),
        "completed": by_status.get("Completed", 0),
        "failed": by_status.get("Failed", 0),
        "pending": by_status.get("Pending", 0),
        "potential_anomalies": potential_anomalies,
        "review_by_level": {
            "low": review_by_level.get("low", 0),
            "medium": review_by_level.get("medium", 0),
            "high": review_by_level.get("high", 0),
            "unavailable": review_by_level.get("unavailable", 0),
        },
        "high_review": review_by_level.get("high", 0),
        "medium_review": review_by_level.get("medium", 0),
        "low_review": review_by_level.get("low", 0),
        "attack_above_threshold": attack_above,
        "attack_available": attack_available,
        "average_review_score": (
            round(float(average_review), 2) if average_review is not None else None
        ),
        # Screening.risk_score is intentionally never set by the AI modules.
        "average_risk_score": (
            round(float(average_screening_risk), 2)
            if average_screening_risk is not None
            else None
        ),
        "last_screening_at": last_screening.isoformat() if last_screening else None,
    }


__all__ = ["screening_stats", "review_levels_for_screenings"]
