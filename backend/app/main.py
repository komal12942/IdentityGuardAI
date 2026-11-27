
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.auth import router as auth_router
from app.database.init_db import init_db


app = FastAPI(
    title="AI-Based Fake Identity and Document Screening System",
    description="An AI-powered system for identity document screening and verification.",
    version="1.0.0"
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
        "application": "AI-Based Fake Identity and Document Screening System"
    }
