"""
Screening service: runs the document screening workflow and persists results.

Workflow
--------
1. Save document metadata and create a screening record (user-owned).
2. Preprocess the uploaded image (validation, orientation, resize, denoise).
3. OCR + field extraction on the preprocessed image.
4. Tampering analysis on the ORIGINAL uploaded bytes (ELA relies on the file's
   real compression history, which preprocessing would alter).
5. Experimental attack indicator from the trained ONNX model, on the ORIGINAL
   uploaded bytes as well.
6. Transparent review-priority triage of the module outputs (decision support).
7. Save every result and update the screening status.

Nothing here produces an authenticity verdict. ``Screening.risk_score`` stays
NULL, ``Screening.result`` carries only the tampering assessment string, and
the attack indicator plus the review priority live in their own tables.
"""

import logging
import os
from datetime import timezone

from sqlalchemy.orm import Session

from app.ai_modules.preprocessing import preprocess_image, PreprocessingError
from app.ai_modules.ocr import process_document, OCR_NOTICE
from app.ai_modules.tampering import analyze_tampering, TAMPERING_NOTICE
from app.ai_modules.attack_indicator import (
    analyze_attack_indicator,
    ATTACK_INDICATOR_NOTICE,
)
from app.ai_modules.decision_support import (
    REVIEW_LEVEL_LABELS,
    REVIEW_NOTICE,
    WEIGHTS,
    assess_review_priority,
)
from app.database import analytics, crud
from app.database.models import Document
from app.services.document_store import (
    find_document_image,
    save_document_image,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

RISK_NOTICE = REVIEW_NOTICE


class ScreeningInputError(Exception):
    """The uploaded file could not be screened (invalid image, etc.)."""


def _iso(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _safe_file_name(file_name):
    name = os.path.basename((file_name or "").replace("\\", "/")).strip()
    return (name or "upload")[:255]


def _stored_review(risk):
    """The JSON column is a dict written by this service; stay defensive."""
    payload = risk.fraud_indicators

    if isinstance(payload, dict):
        return payload

    return {}


def run_document_screening(
    db: Session,
    user_id: int,
    file_name: str,
    file_type: str,
    data: bytes,
    document_type: str = "Identity Document",
):
    """Run the full workflow and return the saved screening detail."""
    document = crud.create_document(
        db,
        user_id,
        _safe_file_name(file_name),
        (file_type or "")[:100],
        len(data),
        (document_type or "Identity Document")[:100],
    )
    screening = crud.create_screening(db, user_id, "Document", document.id)
    screening_id = screening.id

    # Keep the uploaded original next to its document row: the record, not a
    # file name, is what later resolves the preview image.
    if save_document_image(user_id, document.id, data) is None:
        logger.warning(
            "Screening %s has no stored source image (unsupported upload)",
            screening_id,
        )

    try:
        try:
            prepared = preprocess_image(data)
        except PreprocessingError as exc:
            crud.update_screening(
                db,
                screening_id,
                user_id,
                "Failed",
                remarks=f"Preprocessing failed: {exc}",
            )
            raise ScreeningInputError(str(exc)) from exc

        ocr_result = process_document(prepared)
        tampering = analyze_tampering(data)

        remarks = []

        ocr_ok = ocr_result.status in ("ok", "no_text")
        if ocr_ok:
            ocr_data = ocr_result.ocr
            crud.save_ocr_result(
                db,
                screening_id,
                user_id,
                extracted_text=ocr_data.raw_text if ocr_data else None,
                extracted_fields=(
                    ocr_result.fields.to_dict() if ocr_result.fields else None
                ),
                confidence_score=(
                    ocr_data.mean_confidence if ocr_data else None
                ),
            )
        else:
            message = (
                ocr_result.error.message if ocr_result.error else "unknown error"
            )
            remarks.append(f"OCR failed: {message}")

        tampering_payload = None

        if tampering.ok:
            tampering_payload = tampering.result.to_dict()
            crud.save_tampering_analysis(
                db,
                screening_id,
                user_id,
                assessment=tampering.assessment,
                indicators=tampering_payload.get("indicators"),
                details=tampering_payload,
            )
        else:
            message = (
                tampering.error.message if tampering.error else "unknown error"
            )
            remarks.append(f"Tampering analysis failed: {message}")

        # The attack indicator is independent: it never affects the screening
        # status, result, risk score or the tampering assessment.
        attack = analyze_attack_indicator(data)

        if not attack.ok:
            message = (
                attack.error.message if attack.error else "unknown error"
            )
            remarks.append(f"Attack indicator {attack.status}: {message}")

        crud.save_attack_indicator(
            db,
            screening_id,
            user_id,
            status=attack.status,
            score=attack.score,
            threshold=attack.threshold,
            above_threshold=attack.above_threshold,
            details=attack.to_dict(),
        )

        # Decision support: a transparent rule-based triage of what actually
        # ran. It is stored on its own row and never written back into
        # Screening.result or Screening.risk_score.
        review = assess_review_priority(
            tampering_payload=tampering_payload,
            attack_payload=attack.to_dict(),
            ocr_status=ocr_result.status,
        )

        crud.save_risk_assessment(
            db,
            screening_id,
            user_id,
            risk_score=review.score,
            risk_level=review.level,
            document_authenticity=None,
            tampering_detected=None,
            fraud_indicators={
                "findings": review.findings,
                "components": review.components,
                "limitations": review.limitations,
                "notice": review.notice,
                "weights": dict(WEIGHTS),
            },
            findings="\n".join(review.findings) or None,
            recommendation=review.recommendation,
        )

        crud.update_screening(
            db,
            screening_id,
            user_id,
            "Completed" if (ocr_ok and tampering.ok) else "Failed",
            result=tampering.assessment if tampering.ok else None,
            risk_score=None,
            remarks="; ".join(remarks) or None,
        )

    except ScreeningInputError:
        raise
    except Exception:
        logger.exception("Unexpected failure during screening %s", screening_id)
        db.rollback()
        crud.update_screening(
            db,
            screening_id,
            user_id,
            "Failed",
            remarks="An unexpected error occurred during screening.",
        )
        raise

    return get_screening_detail(db, screening_id, user_id)


def get_screening_detail(db: Session, screening_id: int, user_id: int):
    """Full saved result for one screening owned by the user, or None."""
    results = crud.get_screening_results(db, screening_id, user_id)
    if results is None:
        return None

    screening = results["screening"]
    document = (
        db.get(Document, screening.document_id)
        if screening.document_id is not None
        else None
    )
    document_id = document.id if document is not None else None
    has_preview = (
        document_id is not None
        and find_document_image(user_id, document_id) is not None
    )

    ocr = results["ocr_results"][-1] if results["ocr_results"] else None
    tampering = (
        results["tampering_analyses"][-1]
        if results["tampering_analyses"]
        else None
    )
    risk = results["risk_assessments"][-1] if results["risk_assessments"] else None
    attack = (
        results["attack_indicators"][-1]
        if results["attack_indicators"]
        else None
    )

    stored_review = _stored_review(risk) if risk else {}

    return {
        "id": screening.id,
        "face_verifications": [
            {
                "id": item.id,
                "similarity_score": item.similarity_score,
                "is_match": item.is_match,
                "liveness_detected": item.liveness_detected,
                "remarks": item.remarks,
            }
            for item in results["face_verifications"]
        ],
        "document_id": document_id,
        "preview_url": (
            f"/api/v1/screenings/{screening.id}/document" if has_preview else None
        ),
        "file_name": document.file_name if document else None,
        "file_type": document.file_type if document else None,
        "file_size": document.file_size if document else None,
        "document_type": document.document_type if document else None,
        "status": screening.status,
        "result": screening.result,
        "risk_score": screening.risk_score,
        "remarks": screening.remarks,
        "created_at": _iso(screening.created_at),
        "completed_at": _iso(screening.completed_at),
        "ocr": (
            {
                "extracted_text": ocr.extracted_text,
                "extracted_fields": ocr.extracted_fields,
                "confidence_score": ocr.confidence_score,
            }
            if ocr
            else None
        ),
        "tampering": (
            {
                "assessment": tampering.assessment,
                "indicators": tampering.indicators,
                "details": tampering.details,
            }
            if tampering
            else None
        ),
        "attack_indicator": (
            {
                "status": attack.status,
                "score": attack.score,
                "threshold": attack.threshold,
                "above_threshold": attack.above_threshold,
                "details": attack.details,
                "notice": ATTACK_INDICATOR_NOTICE,
            }
            if attack
            else None
        ),
        "risk_assessment": (
            {
                "score": risk.risk_score,
                "level": risk.risk_level,
                "label": REVIEW_LEVEL_LABELS.get(
                    risk.risk_level, "Review priority not available"
                ),
                "findings": stored_review.get("findings", []),
                "components": stored_review.get("components", []),
                "limitations": stored_review.get("limitations", []),
                "recommendation": risk.recommendation,
                "notice": stored_review.get("notice", REVIEW_NOTICE),
                "weights": stored_review.get("weights"),
                "document_authenticity": risk.document_authenticity,
                "tampering_detected": risk.tampering_detected,
            }
            if risk
            else None
        ),
        "notices": {
            "ocr": OCR_NOTICE,
            "tampering": TAMPERING_NOTICE,
            "risk": REVIEW_NOTICE,
            "attack_indicator": ATTACK_INDICATOR_NOTICE,
        },
    }


def list_screening_history(db: Session, user_id: int, limit: int = 100):
    """Summaries of the user's own screenings, newest first."""
    screenings = crud.get_screening_history(db, user_id, limit)
    reviews = analytics.review_levels_for_screenings(
        db, [item.id for item in screenings]
    )

    rows = []
    for screening in screenings:
        document = (
            db.get(Document, screening.document_id)
            if screening.document_id is not None
            else None
        )
        review = reviews.get(screening.id, {})
        rows.append(
            {
                "id": screening.id,
                "document_id": document.id if document else None,
                "preview_url": (
                    f"/api/v1/screenings/{screening.id}/document"
                    if document is not None
                    and find_document_image(user_id, document.id) is not None
                    else None
                ),
                "file_name": document.file_name if document else None,
                "document_type": document.document_type if document else None,
                "status": screening.status,
                "result": screening.result,
                "risk_score": screening.risk_score,
                "review_level": review.get("review_level"),
                "review_score": review.get("review_score"),
                "created_at": _iso(screening.created_at),
            }
        )
    return rows

