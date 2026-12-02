
from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException
)

from starlette.concurrency import run_in_threadpool

from app.auth import get_current_user
from app.database.models import User

from app.ai_modules.face_verification import (
    analyze_face_inputs
)


router = APIRouter(
    prefix="/api/v1/face",
    tags=["Face Verification"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024


async def read_image(file: UploadFile):

    try:

        content = await file.read(MAX_FILE_SIZE + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty image file."
            )

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB limit."
            )

        return content

    finally:

        await file.close()


@router.post("/verify")
async def verify_face(
    document: UploadFile = File(...),
    selfie: UploadFile = File(...),
    user: User = Depends(get_current_user)
):

    document_bytes = await read_image(document)
    selfie_bytes = await read_image(selfie)

    result = await run_in_threadpool(
        analyze_face_inputs,
        document_bytes,
        selfie_bytes
    )

    return result
