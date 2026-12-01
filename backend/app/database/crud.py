from datetime import datetime, timezone

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.models import (
    Document,
    Screening,
    OCRResult,
    TamperingAnalysis,
    FaceVerification,
    RiskAssessment,
    AttackIndicator
)


# SAVE DOCUMENT METADATA

def create_document(
    db: Session,
    user_id: int,
    file_name: str,
    file_type: str,
    file_size: int,
    document_type: str = None
):
    document = Document(
        user_id=user_id,
        file_name=file_name,
        file_type=file_type,
        file_size=file_size,
        document_type=document_type
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


# GET USER DOCUMENTS

def get_user_documents(db: Session, user_id: int):
    return (
        db.query(Document)
        .filter(Document.user_id == user_id)
        .order_by(Document.uploaded_at.desc())
        .all()
    )


# CREATE SCREENING RECORD

def create_screening(
    db: Session,
    user_id: int,
    screening_type: str,
    document_id: int = None
):
    if document_id is not None:
        document = (
            db.query(Document)
            .filter(
                Document.id == document_id,
                Document.user_id == user_id
            )
            .first()
        )

        if document is None:
            raise ValueError("Document not found")

    screening = Screening(
        user_id=user_id,
        document_id=document_id,
        screening_type=screening_type,
        status="Pending"
    )

    db.add(screening)
    db.commit()
    db.refresh(screening)

    return screening


# GET INDIVIDUAL SCREENING

def get_screening(
    db: Session,
    screening_id: int,
    user_id: int
):
    return (
        db.query(Screening)
        .filter(
            Screening.id == screening_id,
            Screening.user_id == user_id
        )
        .first()
    )


# GET SCREENING HISTORY

def get_screening_history(
    db: Session,
    user_id: int,
    limit: int = 100
):
    return (
        db.query(Screening)
        .filter(Screening.user_id == user_id)
        .order_by(Screening.created_at.desc())
        .limit(max(1, min(limit, 100)))
        .all()
    )


# UPDATE SCREENING RESULT

def update_screening(
    db: Session,
    screening_id: int,
    user_id: int,
    status: str,
    result: str = None,
    risk_score: float = None,
    remarks: str = None
):
    screening = get_screening(
        db,
        screening_id,
        user_id
    )

    if screening is None:
        raise ValueError("Screening not found")

    screening.status = status
    screening.result = result
    screening.risk_score = risk_score
    screening.remarks = remarks

    if status in ["Completed", "Failed"]:
        screening.completed_at = datetime.now(
            timezone.utc
        )

    db.commit()
    db.refresh(screening)

    return screening


# SAVE OCR RESULTS

def save_ocr_result(
    db: Session,
    screening_id: int,
    user_id: int,
    extracted_text: str = None,
    extracted_fields: dict = None,
    confidence_score: float = None
):
    if get_screening(db, screening_id, user_id) is None:
        raise ValueError("Screening not found")

    ocr = OCRResult(
        screening_id=screening_id,
        extracted_text=extracted_text,
        extracted_fields=extracted_fields,
        confidence_score=confidence_score
    )

    db.add(ocr)
    db.commit()
    db.refresh(ocr)

    return ocr


# SAVE TAMPERING ANALYSIS RESULTS

def save_tampering_analysis(
    db: Session,
    screening_id: int,
    user_id: int,
    assessment: str = None,
    indicators: dict = None,
    details: dict = None
):
    if get_screening(db, screening_id, user_id) is None:
        raise ValueError("Screening not found")

    tampering = TamperingAnalysis(
        screening_id=screening_id,
        assessment=assessment,
        indicators=indicators,
        details=details
    )

    db.add(tampering)
    db.commit()
    db.refresh(tampering)

    return tampering


# SAVE FACE VERIFICATION RESULTS

def save_face_verification(
    db: Session,
    screening_id: int,
    user_id: int,
    similarity_score: float = None,
    is_match: bool = None,
    liveness_detected: bool = None,
    remarks: str = None
):
    if get_screening(db, screening_id, user_id) is None:
        raise ValueError("Screening not found")

    face = FaceVerification(
        screening_id=screening_id,
        similarity_score=similarity_score,
        is_match=is_match,
        liveness_detected=liveness_detected,
        remarks=remarks
    )

    db.add(face)
    db.commit()
    db.refresh(face)

    return face


# SAVE RISK ASSESSMENT

def save_risk_assessment(
    db: Session,
    screening_id: int,
    user_id: int,
    risk_score: float = None,
    risk_level: str = None,
    document_authenticity: float = None,
    tampering_detected: bool = None,
    fraud_indicators: list = None,
    findings: str = None,
    recommendation: str = None
):
    if get_screening(db, screening_id, user_id) is None:
        raise ValueError("Screening not found")

    risk = RiskAssessment(
        screening_id=screening_id,
        risk_score=risk_score,
        risk_level=risk_level,
        document_authenticity=document_authenticity,
        tampering_detected=tampering_detected,
        fraud_indicators=fraud_indicators,
        findings=findings,
        recommendation=recommendation
    )

    db.add(risk)
    db.commit()
    db.refresh(risk)

    return risk


# SAVE EXPERIMENTAL ATTACK INDICATOR
# Kept independent of Screening.result / risk_score and tampering results.

def save_attack_indicator(
    db: Session,
    screening_id: int,
    user_id: int,
    status: str = None,
    score: float = None,
    threshold: float = None,
    above_threshold: bool = None,
    details: dict = None
):
    if get_screening(db, screening_id, user_id) is None:
        raise ValueError("Screening not found")

    indicator = AttackIndicator(
        screening_id=screening_id,
        status=status,
        score=score,
        threshold=threshold,
        above_threshold=above_threshold,
        details=details
    )

    db.add(indicator)
    db.commit()
    db.refresh(indicator)

    return indicator


# GET COMPLETE SCREENING RESULTS

def get_screening_results(
    db: Session,
    screening_id: int,
    user_id: int
):
    screening = get_screening(
        db,
        screening_id,
        user_id
    )

    if screening is None:
        return None

    return {
        "screening": screening,

        "ocr_results": db.query(OCRResult).filter(
            OCRResult.screening_id == screening_id
        ).all(),

        "tampering_analyses": db.query(
            TamperingAnalysis
        ).filter(
            TamperingAnalysis.screening_id == screening_id
        ).all(),

        "face_verifications": db.query(
            FaceVerification
        ).filter(
            FaceVerification.screening_id == screening_id
        ).all(),

        "risk_assessments": db.query(
            RiskAssessment
        ).filter(
            RiskAssessment.screening_id == screening_id
        ).all(),

        "attack_indicators": db.query(
            AttackIndicator
        ).filter(
            AttackIndicator.screening_id == screening_id
        ).all()
    }


# DASHBOARD STATISTICS (computed from the user's own records only)

def get_screening_stats(
    db: Session,
    user_id: int
):
    status_rows = (
        db.query(Screening.status, func.count(Screening.id))
        .filter(Screening.user_id == user_id)
        .group_by(Screening.status)
        .all()
    )

    by_status = {status: count for status, count in status_rows}

    average_risk = (
        db.query(func.avg(Screening.risk_score))
        .filter(
            Screening.user_id == user_id,
            Screening.risk_score.isnot(None)
        )
        .scalar()
    )

    potential_anomalies = (
        db.query(func.count(func.distinct(Screening.id)))
        .join(
            TamperingAnalysis,
            TamperingAnalysis.screening_id == Screening.id
        )
        .filter(
            Screening.user_id == user_id,
            TamperingAnalysis.assessment == "potential_anomalies"
        )
        .scalar()
    )

    return {
        "total": sum(by_status.values()),
        "completed": by_status.get("Completed", 0),
        "failed": by_status.get("Failed", 0),
        "pending": by_status.get("Pending", 0),
        "potential_anomalies": potential_anomalies or 0,
        "average_risk_score": (
            round(float(average_risk), 2)
            if average_risk is not None
            else None
        )
    }


# DELETE SCREENING AND ASSOCIATED RESULTS

def delete_screening(
    db: Session,
    screening_id: int,
    user_id: int
):
    screening = get_screening(
        db,
        screening_id,
        user_id
    )

    if screening is None:
        return False

    try:
        db.query(OCRResult).filter(
            OCRResult.screening_id == screening_id
        ).delete()

        db.query(TamperingAnalysis).filter(
            TamperingAnalysis.screening_id == screening_id
        ).delete()

        db.query(FaceVerification).filter(
            FaceVerification.screening_id == screening_id
        ).delete()

        db.query(RiskAssessment).filter(
            RiskAssessment.screening_id == screening_id
        ).delete()

        db.query(AttackIndicator).filter(
            AttackIndicator.screening_id == screening_id
        ).delete()

        db.delete(screening)
        db.commit()

        return True

    except Exception:
        db.rollback()
        raise