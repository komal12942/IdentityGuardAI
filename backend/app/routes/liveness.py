
import json
import subprocess
import tempfile

from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException
)

from app.auth import get_current_user
from app.database.models import User

from app.ai_modules.face_verification import (
    analyze_face_inputs
)


router = APIRouter(
    prefix="/api/v1/liveness",
    tags=["Liveness Detection"]
)

BACKEND_DIR = Path(__file__).resolve().parents[2]

PROJECT_DIR = BACKEND_DIR.parent

LIVENESS_PYTHON = (
    PROJECT_DIR
    / ".venv-liveness"
    / "Scripts"
    / "python.exe"
)

MAX_VIDEO_BYTES = 20 * 1024 * 1024

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".webm",
    ".avi",
    ".mov"
}


# ==========================================
# STANDALONE LIVENESS DETECTION
# ==========================================

@router.post("/check")
def check_liveness(
    video: UploadFile = File(...),
    user: User = Depends(get_current_user)
):

    suffix = Path(
        video.filename or ""
    ).suffix.lower()

    try:
        content = video.file.read(
            MAX_VIDEO_BYTES + 1
        )
    finally:
        video.file.close()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported video format."
        )

    if not LIVENESS_PYTHON.is_file():
        raise HTTPException(
            status_code=503,
            detail="Liveness environment is unavailable."
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty video file."
        )

    if len(content) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds the 20 MB limit."
        )

    with tempfile.TemporaryDirectory() as temp_dir:

        video_path = (
            Path(temp_dir) / f"capture{suffix}"
        )

        video_path.write_bytes(content)

        try:

            process = subprocess.run(
                [
                    str(LIVENESS_PYTHON),
                    "-m",
                    "app.ai_modules.liveness_worker",
                    str(video_path)
                ],
                cwd=str(BACKEND_DIR),
                capture_output=True,
                text=True,
                timeout=90,
                check=True
            )

            return json.loads(process.stdout)

        except subprocess.TimeoutExpired:

            raise HTTPException(
                status_code=504,
                detail="Liveness analysis timed out."
            )

        except (
            subprocess.SubprocessError,
            json.JSONDecodeError,
            OSError
        ):

            raise HTTPException(
                status_code=503,
                detail="Liveness processing is unavailable."
            )


# ==========================================
# COMBINED FACE AND LIVENESS VERIFICATION
# ==========================================

@router.post("/verify-identity")
def verify_identity(
    document: UploadFile = File(...),
    video: UploadFile = File(...),
    user: User = Depends(get_current_user)
):

    suffix = Path(
        video.filename or ""
    ).suffix.lower()

    try:

        document_bytes = document.file.read(
            MAX_DOCUMENT_BYTES + 1
        )

        video_bytes = video.file.read(
            MAX_VIDEO_BYTES + 1
        )

    finally:

        document.file.close()
        video.file.close()

    if not document_bytes or not video_bytes:
        raise HTTPException(
            status_code=400,
            detail="Document and video are required."
        )

    if len(document_bytes) > MAX_DOCUMENT_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Document exceeds 10 MB."
        )

    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds 20 MB."
        )

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported video format."
        )

    if not LIVENESS_PYTHON.is_file():
        raise HTTPException(
            status_code=503,
            detail="Liveness environment unavailable."
        )

    with tempfile.TemporaryDirectory() as temp_dir:

        video_path = (
            Path(temp_dir) / f"capture{suffix}"
        )

        selfie_path = (
            Path(temp_dir) / "selfie.jpg"
        )

        video_path.write_bytes(video_bytes)

        try:

            process = subprocess.run(
                [
                    str(LIVENESS_PYTHON),
                    "-m",
                    "app.ai_modules.liveness_worker",
                    str(video_path),
                    str(selfie_path)
                ],
                cwd=str(BACKEND_DIR),
                capture_output=True,
                text=True,
                timeout=90,
                check=True
            )

            liveness = json.loads(process.stdout)

        except subprocess.TimeoutExpired:

            raise HTTPException(
                status_code=504,
                detail="Liveness analysis timed out."
            )

        except (
            subprocess.SubprocessError,
            json.JSONDecodeError,
            OSError
        ):

            raise HTTPException(
                status_code=503,
                detail="Liveness processing unavailable."
            )

        if (
            not liveness.get("challenge_completed")
            or not selfie_path.is_file()
        ):

            return {
                "status": "review_required",
                "liveness": liveness,
                "face_verification": None,
                "message": (
                    "Blink challenge or comparison "
                    "frame extraction was not completed."
                )
            }

        face_result = analyze_face_inputs(
            document_bytes,
            selfie_path.read_bytes()
        )

        face_result["liveness_status"] = (
            liveness["status"]
        )

        face_result["limitations"] = [
            item
            for item in face_result.get("limitations", [])
            if item != "Liveness detection is not yet implemented."
        ]

        comparison_completed = (
            face_result["face_comparison_status"]
            == "completed"
        )

        return {
            "status": (
                "analysis_completed"
                if comparison_completed
                else "review_required"
            ),
            "liveness": liveness,
            "face_verification": face_result,
            "message": (
                "Experimental identity screening completed."
                if comparison_completed
                else "Face comparison could not be completed."
            ),
            "limitations": [
                "Blink detection does not prove genuine liveness.",
                "Face continuity across video frames is not verified.",
                "No identity acceptance threshold has been validated.",
                "Manual review is required."
            ]
        }



# DATABASE-LINKED IDENTITY VERIFICATION

from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.database import crud
from app.services.document_store import find_document_image
from io import BytesIO


@router.post("/screenings/{screening_id}/verify")
def verify_saved_screening(
    screening_id: int,
    video: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    screening = crud.get_screening(
        db, screening_id, user.id
    )

    if screening is None or screening.document_id is None:
        video.file.close()
        raise HTTPException(
            status_code=404,
            detail="Screening not found."
        )

    stored = find_document_image(
        user.id, screening.document_id
    )

    if stored is None:
        video.file.close()
        raise HTTPException(
            status_code=404,
            detail="Original document is unavailable."
        )

    path, media_type = stored

    try:
        with path.open("rb") as source:
            document_bytes = source.read(
                MAX_DOCUMENT_BYTES + 1
            )
    except OSError:
        video.file.close()
        raise HTTPException(
            status_code=404,
            detail="Unable to read original document."
        )

    document = UploadFile(
        file=BytesIO(document_bytes),
        filename=path.name
    )

    result = verify_identity(
        document=document,
        video=video,
        user=user
    )

    face = result.get("face_verification") or {}
    liveness = result.get("liveness") or {}

    remarks = (
        "Experimental face comparison. "
        f"Blink count: {liveness.get('blink_count', 0)}. "
        f"Blink challenge: {liveness.get('status', 'unknown')}. "
        "Genuine liveness and identity are not established. "
        "Manual review required."
    )

    try:
        saved = crud.save_face_verification(
            db=db,
            screening_id=screening_id,
            user_id=user.id,
            similarity_score=face.get("similarity_score"),
            is_match=None,
            liveness_detected=None,
            remarks=remarks
        )
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save verification results."
        )

    result["screening_id"] = screening_id
    result["verification_id"] = saved.id
    result["saved_to_database"] = True

    return result
