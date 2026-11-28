"""Authenticated document screening endpoints."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import crud
from app.database.connection import get_db
from app.database.models import User
from app.services.screening_service import (
    MAX_UPLOAD_BYTES,
    ScreeningInputError,
    get_screening_detail,
    list_screening_history,
    run_document_screening,
)

router = APIRouter(
    prefix="/api/v1/screenings",
    tags=["Screenings"],
)


@router.post("", status_code=201)
def create_screening(
    file: UploadFile = File(...),
    document_type: str = Form("Identity Document"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload an identity document and run the screening workflow."""
    # Read at most one byte over the limit so oversized files are rejected
    # without loading them fully into memory.
    data = file.file.read(MAX_UPLOAD_BYTES + 1)

    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB upload limit.",
        )

    try:
        return run_document_screening(
            db,
            user.id,
            file.filename,
            file.content_type,
            data,
            document_type,
        )
    except ScreeningInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("")
def screening_history(
    limit: int = 100,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The authenticated user's screening history, newest first."""
    return list_screening_history(db, user.id, limit)


# Declared before "/{screening_id}" so "stats" is not parsed as an id.
@router.get("/stats")
def screening_stats(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Dashboard statistics computed from the user's own records."""
    return crud.get_screening_stats(db, user.id)


@router.get("/{screening_id}")
def screening_detail(
    screening_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Saved results for one screening owned by the user."""
    detail = get_screening_detail(db, screening_id, user.id)

    if detail is None:
        raise HTTPException(status_code=404, detail="Screening not found")

    return detail