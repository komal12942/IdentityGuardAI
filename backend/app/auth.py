
import os
import jwt
import secrets
import hashlib

from pathlib import Path
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.database.connection import get_db
from app.database.models import User, AuthSession


# Secret configuration

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.getenv("JWT_SECRET")

if not SECRET_KEY or len(SECRET_KEY) < 32:
    raise RuntimeError("JWT_SECRET is missing or too short")

ALGORITHM = "HS256"

password_hash = PasswordHash.recommended()

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

bearer = HTTPBearer(auto_error=False)


# Request models

class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class ProfileRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=100)
    phone: str = Field(default="", max_length=20)
    organization: str = Field(default="", max_length=150)


# Helper functions

def digest_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def user_info(user):
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "phone": user.phone,
        "organization": user.organization,
        "created_at": user.created_at
    }


# Verify authenticated user

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    db: Session = Depends(get_db)
):
    if not credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required"
        )

    token = credentials.credentials

    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["exp", "sub", "jti"]}
        )

        user_id = int(payload["sub"])

    except (jwt.InvalidTokenError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session"
        )

    session = db.get(
        AuthSession,
        digest_token(token)
    )

    user = db.get(User, user_id)

    if not session or not user or session.user_id != user_id:
        raise HTTPException(
            status_code=401,
            detail="Session is no longer active"
        )

    return user


# Register a new user

@router.post("/register", status_code=201)
def register(
    data: RegisterRequest,
    db: Session = Depends(get_db)
):
    email = data.email.lower()
    name = data.full_name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Full name is required"
        )

    existing_user = db.query(User).filter(
        User.email == email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    new_user = User(
        full_name=name,
        email=email,
        hashed_password=password_hash.hash(data.password)
    )

    db.add(new_user)

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    db.refresh(new_user)

    return {
        "message": "Registration successful",
        "user": user_info(new_user)
    }


# Login

@router.post("/login")
def login(
    data: LoginRequest,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == data.email.lower()
    ).first()

    if not user or not password_hash.verify(
        data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    token = jwt.encode(
        {
            "sub": str(user.id),
            "jti": secrets.token_hex(16),
            "exp": datetime.now(timezone.utc)
                   + timedelta(hours=1)
        },
        SECRET_KEY,
        algorithm=ALGORITHM
    )

    session = AuthSession(
        token_hash=digest_token(token),
        user_id=user.id
    )

    db.add(session)
    db.commit()

    return {
        "message": "Login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": user_info(user)
    }


# Get current user profile

@router.get("/me")
def get_profile(
    user: User = Depends(get_current_user)
):
    return user_info(user)


# Update user profile

@router.put("/profile")
def update_profile(
    data: ProfileRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    name = data.full_name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Full name is required"
        )

    user.full_name = name
    user.phone = data.phone.strip()
    user.organization = data.organization.strip()

    db.commit()
    db.refresh(user)

    return {
        "message": "Profile updated successfully",
        "user": user_info(user)
    }


# Logout

@router.post("/logout")
def logout(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    session = db.get(
        AuthSession,
        digest_token(credentials.credentials)
    )

    if session:
        db.delete(session)
        db.commit()

    return {
        "message": "Logged out successfully"
    }
