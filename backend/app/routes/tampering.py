
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from app.ai_modules.tampering import analyze_tampering

router = APIRouter(
    prefix="/api/v1/tampering",
    tags=["Tampering Detection"],
)


@router.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    """
    Upload an identity document and analyze it for potential tampering.
    """

    image_bytes = await file.read()

    analysis = analyze_tampering(image_bytes)
    response = analysis.to_dict()

    if not analysis.ok:
        return JSONResponse(
            status_code=422,
            content=response,
        )

    return response
