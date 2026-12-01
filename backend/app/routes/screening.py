"""Authenticated document screening endpoints."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import analytics, crud
from app.database.connection import get_db
from app.database.models import Document, User
from app.services.document_store import (
    find_document_image,
    remove_document_image,
)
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
    return analytics.screening_stats(db, user.id)


@router.get("/{screening_id}/document")
def screening_document(
    screening_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The original upload of one screening, resolved from its own record.

    The file is found from the user id and the document row of the screening,
    never from a stored or hard-coded file name, so a record can only show the
    image that was uploaded for it.  Missing images (records created before the
    upload was kept, or a failed write) answer 404 instead of another file.
    """
    screening = crud.get_screening(db, screening_id, user.id)

    if screening is None or screening.document_id is None:
        raise HTTPException(status_code=404, detail="Stored document not found")

    stored = find_document_image(user.id, screening.document_id)

    if stored is None:
        raise HTTPException(status_code=404, detail="Stored document not found")

    path, media_type = stored
    document = db.get(Document, screening.document_id)

    return FileResponse(
        path,
        media_type=media_type,
        filename=document.file_name if document is not None else path.name,
        content_disposition_type="inline",
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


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


@router.delete("/{screening_id}")
def delete_screening(
    screening_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete one of the user's screenings, its results and its stored image."""
    screening = crud.get_screening(db, screening_id, user.id)

    if screening is None:
        raise HTTPException(status_code=404, detail="Screening not found")

    document_id = screening.document_id

    if not crud.delete_screening(db, screening_id, user.id):
        raise HTTPException(status_code=404, detail="Screening not found")

    if document_id is not None:
        remove_document_image(user.id, document_id)

    return {"message": "Screening deleted", "id": screening_id}
