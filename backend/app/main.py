
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.tampering import router as tampering_router

app = FastAPI(
    title="AI-Based Fake Identity and Document Screening System",
    description="An AI-powered system for identity document screening and verification.",
    version="1.0.0"
)

# Allow frontend communication during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(tampering_router)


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
        "application": "AI-Based Fake Identity Screening System"
    }
