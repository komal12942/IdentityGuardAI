from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.auth import router as auth_router
from app.database.init_db import init_db


from app.routes.tampering import router as tampering_router
from app.routes.screening import router as screening_router
from app.routes.samples import router as samples_router
from app.routes.face_verification import router as face_verification_router
from app.routes.liveness import router as liveness_router

app = FastAPI(
    title="AI-Based Fake Identity and Document Screening System",
    description=(
        "CPU-only identity document screening: preprocessing, OCR, tampering "
        "indicators, an experimental ONNX attack indicator and a transparent "
        "review-priority triage. No module issues an authenticity verdict."
    ),
    version="1.1.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Register API routers
app.include_router(tampering_router)
app.include_router(screening_router)
app.include_router(samples_router)
app.include_router(face_verification_router)
app.include_router(liveness_router)

# Initialize database tables
init_db()


# Include authentication routes
app.include_router(auth_router)


@app.get("/")
def home():
    return {
        "message": "Fake Identity Screening System Backend is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AI-Based Fake Identity and Document Screening System",
        "version": "1.1.0"
    }


@app.get("/api/v1/health")
def api_health_check():
    """Same payload under the API prefix, used by the frontend health pill."""
    return health_check()
