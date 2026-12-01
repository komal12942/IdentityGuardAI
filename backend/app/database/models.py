from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    Float,
    Text,
    Boolean,
    JSON
)

from .connection import Base


# USER ACCOUNTS

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    full_name = Column(String(100), nullable=False)

    email = Column(
        String(255),
        unique=True,
        index=True,
        nullable=False
    )

    hashed_password = Column(String(255), nullable=False)

    phone = Column(String(20), default="")

    organization = Column(String(150), default="")

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# AUTHENTICATION SESSIONS

class AuthSession(Base):
    __tablename__ = "auth_sessions"

    token_hash = Column(String(64), primary_key=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )


# DOCUMENT INFORMATION

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True
    )

    file_name = Column(String(255), nullable=False)

    file_type = Column(String(100))

    file_size = Column(Integer)

    document_type = Column(String(100))

    uploaded_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# SCREENING RECORDS

class Screening(Base):
    __tablename__ = "screenings"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True
    )

    document_id = Column(
        Integer,
        ForeignKey("documents.id"),
        nullable=True
    )

    screening_type = Column(
        String(50),
        nullable=False
    )

    status = Column(
        String(50),
        default="Pending"
    )

    result = Column(String(50))

    risk_score = Column(Float)

    remarks = Column(Text)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )

    completed_at = Column(DateTime, nullable=True)


# OCR EXTRACTION RESULTS

class OCRResult(Base):
    __tablename__ = "ocr_results"

    id = Column(Integer, primary_key=True, index=True)

    screening_id = Column(
        Integer,
        ForeignKey("screenings.id"),
        nullable=False,
        index=True
    )

    extracted_text = Column(Text)

    extracted_fields = Column(JSON)

    confidence_score = Column(Float)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# TAMPERING ANALYSIS RESULTS
# Stores the cautious assessment string and the full analysis payload
# (ELA, local anomalies, consistency, indicators, warnings, limitations).
# The assessment is NOT an authenticity verdict.

class TamperingAnalysis(Base):
    __tablename__ = "tampering_analyses"

    id = Column(Integer, primary_key=True, index=True)

    screening_id = Column(
        Integer,
        ForeignKey("screenings.id"),
        nullable=False,
        index=True
    )

    assessment = Column(String(50))

    indicators = Column(JSON)

    details = Column(JSON)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# FACE VERIFICATION RESULTS

class FaceVerification(Base):
    __tablename__ = "face_verifications"

    id = Column(Integer, primary_key=True, index=True)

    screening_id = Column(
        Integer,
        ForeignKey("screenings.id"),
        nullable=False,
        index=True
    )

    similarity_score = Column(Float)

    is_match = Column(Boolean, nullable=True)

    liveness_detected = Column(Boolean, nullable=True)

    remarks = Column(Text)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# RISK ASSESSMENT RESULTS

class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, index=True)

    screening_id = Column(
        Integer,
        ForeignKey("screenings.id"),
        nullable=False,
        index=True
    )

    risk_score = Column(Float)

    risk_level = Column(String(50))

    document_authenticity = Column(Float)

    tampering_detected = Column(Boolean, nullable=True)

    fraud_indicators = Column(JSON)

    findings = Column(Text)

    recommendation = Column(Text)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# EXPERIMENTAL ATTACK INDICATOR RESULTS
# Stores the trained model's score independently of Screening.result,
# Screening.risk_score and the tampering assessment. The score is an attack
# indicator for one manipulation family, never an authenticity verdict.

class AttackIndicator(Base):
    __tablename__ = "attack_indicators"

    id = Column(Integer, primary_key=True, index=True)

    screening_id = Column(
        Integer,
        ForeignKey("screenings.id"),
        nullable=False,
        index=True
    )

    status = Column(String(50))

    score = Column(Float)

    threshold = Column(Float)

    above_threshold = Column(Boolean, nullable=True)

    details = Column(JSON)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )