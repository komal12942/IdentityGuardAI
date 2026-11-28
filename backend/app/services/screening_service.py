"""
Screening service: runs the document screening workflow and persists results.

Workflow
--------
1. Save document metadata and create a screening record (user-owned).
2. Preprocess the uploaded image (validation, orientation, resize, denoise).
3. OCR + field extraction on the preprocessed image.
4. Tampering analysis on the ORIGINAL uploaded bytes (ELA relies on the file's
   real compression history, which preprocessing would alter).
5. Save OCR and tampering results; update the screening status.

No risk score is produced here: the risk scoring module is not implemented yet.
The tampering assessment is a cautious indicator, never an authenticity verdict.
"""

import logging
import os
from datetime import timezone

from sqlalchemy.orm import Session

from app.ai_modules.preprocessing import preprocess_image, PreprocessingError
from app.ai_modules.ocr import process_document, OCR_NOTICE
from app.ai_modules.tampering import analyze_tampering, TAMPERING_NOTICE
from app.database import crud
from app.database.models import Document

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

RISK_NOTICE = (
    "Risk scoring and the decision engine are not implemented yet, "
    "so no risk score or recommendation is produced."
)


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

        if tampering.ok:
            payload = tampering.result.to_dict()
            crud.save_tampering_analysis(
                db,
                screening_id,
                user_id,
                assessment=tampering.assessment,
                indicators=payload.get("indicators"),
                details=payload,
            )
        else:
            message = (
                tampering.error.message if tampering.error else "unknown error"
            )
            remarks.append(f"Tampering analysis failed: {message}")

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

    ocr = results["ocr_results"][-1] if results["ocr_results"] else None
    tampering = (
        results["tampering_analyses"][-1]
        if results["tampering_analyses"]
        else None
    )
    risk = results["risk_assessments"][-1] if results["risk_assessments"] else None

    return {
        "id": screening.id,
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
        "risk_assessment": (
            {
                "risk_score": risk.risk_score,
                "risk_level": risk.risk_level,
                "findings": risk.findings,
                "recommendation": risk.recommendation,
            }
            if risk
            else None
        ),
        "notices": {
            "ocr": OCR_NOTICE,
            "tampering": TAMPERING_NOTICE,
            "risk": RISK_NOTICE,
        },
    }


def list_screening_history(db: Session, user_id: int, limit: int = 100):
    """Summaries of the user's own screenings, newest first."""
    rows = []
    for screening in crud.get_screening_history(db, user_id, limit):
        document = (
            db.get(Document, screening.document_id)
            if screening.document_id is not None
            else None
        )
        rows.append(
            {
                "id": screening.id,
                "file_name": document.file_name if document else None,
                "document_type": document.document_type if document else None,
                "status": screening.status,
                "result": screening.result,
                "risk_score": screening.risk_score,
                "created_at": _iso(screening.created_at),
            }
        )
    return rows