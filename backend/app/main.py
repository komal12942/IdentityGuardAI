from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.auth import router as auth_router
from app.database.init_db import init_db


from app.routes.tampering import router as tampering_router
from app.routes.screening import router as screening_router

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

# Register API routers
app.include_router(tampering_router)
app.include_router(screening_router)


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