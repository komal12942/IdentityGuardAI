# IdentityGuardAI

### AI-Powered Identity & Document Screening System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite)
![Tests](https://img.shields.io/badge/Tests-268%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Academic%20Prototype-orange)

## Overview

IdentityGuardAI is a full-stack AI-assisted identity screening platform
that combines document forensics, optical character recognition,
deep learning, facial verification and blink-based liveness detection.

The system is designed to identify potentially suspicious identity
documents and support human review through explainable screening results.

Developed as a collaborative university mini-project, IdentityGuardAI
is being maintained and extended as a personal engineering portfolio project.

> Project status: Functional academic prototype under development.
> Not intended for production identity verification or automated
> authenticity decisions.

## Application Screenshots

## Key Features

| Module | Implementation |
|---|---|
| Authentication | JWT sessions and Argon2 password hashing |
| Image preprocessing | OpenCV and Pillow |
| OCR | Tesseract text extraction and field confidence |
| Document forensics | ELA, noise, edge and compression analysis |
| Attack detection | MobileNetV2 with ONNX Runtime |
| Risk assessment | Explainable rule-based review priority |
| Face detection | YuNet |
| Facial verification | SFace embeddings and cosine similarity |
| Liveness screening | MediaPipe and Eye Aspect Ratio |
| Webcam recording | Browser MediaRecorder API |
| Database persistence | SQLite and SQLAlchemy |
| Dashboard | Database-driven screening statistics |
| Reports | Printable reports and CSV export |

## System Architecture

```mermaid
flowchart TD
    U[User] --> R[React Frontend]
    R --> A[FastAPI Backend]
    A --> J[JWT Authentication]
    A --> D[Document Screening]
    A --> F[Biometric Verification]
    D --> P[Image Preprocessing]
    P --> O[Tesseract OCR]
    P --> T[Document Forensics]
    P --> M[MobileNetV2 ONNX]
    O --> S[Review Priority]
    T --> S
    M --> S
    F --> L[MediaPipe Blink Detection]
    L --> Y[YuNet Face Detection]
    Y --> E[SFace Embeddings]
    E --> C[Cosine Similarity]
    S --> DB[(SQLite Database)]
    C --> DB
    DB --> R
```

## Technical Implementation

### Document Screening

- Image validation and preprocessing.
- Structured text extraction using Tesseract OCR.
- Error Level Analysis and image forensic indicators.
- Experimental face-text manipulation detection using MobileNetV2.
- Transparent rule-based review priority scoring.

### Facial Verification

The face verification pipeline detects a single face in each input,
aligns facial regions, extracts SFace embeddings and calculates
cosine similarity.

```text
Document image + Video frame
           |
     YuNet detection
           |
    Face alignment
           |
    SFace embeddings
           |
    Cosine similarity
           |
      Manual review
```

Similarity is reported as a mathematical score, not a probability
of identity.

### Blink-Based Liveness Screening

MediaPipe facial landmarks are used to calculate Eye Aspect Ratio (EAR).

The custom blink detection algorithm tracks open, closed and reopened
eye states. Two completed blinks are required before extracting a
comparison frame.

The frontend supports both uploaded videos and direct webcam recording.

### Backend Engineering

- Authenticated REST APIs using FastAPI.
- Multipart image and video uploads.
- User-specific document and screening records.
- Database-backed verification result persistence.
- Input validation and error handling.
- Separate Python environments to isolate conflicting dependencies.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, JavaScript, CSS, Vite |
| Backend | Python, FastAPI, Uvicorn |
| Computer Vision | OpenCV, Pillow, NumPy |
| Machine Learning | MobileNetV2, ONNX Runtime |
| Biometrics | YuNet, SFace, MediaPipe |
| OCR | Tesseract |
| Database | SQLite, SQLAlchemy |
| Security | JWT, Argon2 |
| Testing | Pytest, ESLint |
| Version Control | Git, GitHub |

## My Contributions

**Komal - AI/ML and Full-Stack Integration**

- Implemented YuNet-based face detection.
- Integrated SFace facial feature extraction.
- Developed cosine similarity comparison.
- Implemented EAR-based blink detection.
- Integrated MediaPipe facial landmark processing.
- Developed authenticated face verification and liveness APIs.
- Implemented browser-based webcam recording.
- Connected biometric verification with existing screening records.
- Developed the face verification frontend.
- Resolved dependency conflicts and video decoding issues.
- Performed automated testing, debugging and documentation.

## Engineering Challenges

### OpenCV Dependency Conflict

The main backend and MediaPipe required conflicting OpenCV packages.

Solution: isolated MediaPipe processing in a separate Python virtual
environment and connected it to the backend through subprocess execution.

### Browser Video Compatibility

Browser-generated WebM recordings produced unsupported frame-rate
metadata during OpenCV processing.

Solution: prioritized MP4 recording on compatible browsers while
retaining WebM as a fallback.

### Reliable Failure Handling

Missing faces, invalid files and incomplete blink challenges must not
produce misleading verification results.

Solution: implemented explicit unavailable states, input validation
and manual-review outcomes.

## Installation

### Prerequisites

- Python 3.11
- Node.js 22 LTS recommended
- Tesseract OCR
- Git
- Webcam for direct recording

### 1. Clone the repository

```powershell
git clone https://github.com/komal12942/IdentityGuardAI.git
cd IdentityGuardAI
```

### 2. Set up the backend

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip

.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

.\.venv\Scripts\python.exe -m pip install pytest
```

### 3. Set up the liveness environment

```powershell
py -3.11 -m venv .venv-liveness

.\.venv-liveness\Scripts\python.exe -m pip install -r backend\requirements-liveness.txt
```

### 4. Configure environment variables

Create a local JWT secret if the environment file does not exist:

```powershell
if (-not (Test-Path backend\.env)) {
    $secret = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
    "JWT_SECRET=$secret" | Set-Content backend\.env -Encoding ASCII
}
```

Never commit the actual environment file.

### 5. Start the backend

```powershell
cd backend

..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### 6. Start the frontend

Open a second terminal from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Application: http://localhost:5173

API documentation: http://localhost:8000/docs

The current setup is intended for local Windows development.
A public hosted demonstration is not yet available.

## API Highlights

| Method | Endpoint |
|---|---|
| POST | /auth/register |
| POST | /auth/login |
| GET | /auth/me |
| POST | /api/v1/screenings |
| GET | /api/v1/screenings |
| GET | /api/v1/screenings/stats |
| POST | /api/v1/face/verify |
| POST | /api/v1/liveness/check |
| POST | /api/v1/liveness/verify-identity |
| POST | /api/v1/liveness/screenings/{id}/verify |

## Testing and Results

Latest recorded local test run: December 2, 2026.

| Test | Result |
|---|---|
| Backend automated tests | 268 passed |
| Failed tests | 0 |
| Skipped tests | 1 |
| Frontend production build | Passed |
| ESLint errors | 0 |
| ESLint warnings | 1 |
| Webcam blink challenge | 2/2 detected |
| Verification database saving | Confirmed |

### Run the tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest tests -q

cd ..\frontend
npm run build
npm run lint
```

### Experimental Model Evaluation

MobileNetV2 was evaluated on one internal split of the
face-text manipulation family.

| Metric | Value |
|---|---|
| Sensitivity | 28.13% |
| Specificity | 95.83% |
| Precision | 93.10% |
| ROC-AUC | 0.738 |
| PR-AUC | 0.857 |
| Validation threshold | 0.764894 |

These metrics apply only to the experimental attack indicator,
not the complete identity screening system.

The model misses most manipulations at the selected threshold.
Automated software test results are not AI accuracy measurements.

## Repository Structure

```text
IdentityGuardAI/
|
|-- backend/
|   |-- app/
|   |   |-- ai_modules/
|   |   |-- database/
|   |   |-- routes/
|   |   |-- services/
|   |   |-- auth.py
|   |   |-- main.py
|   |-- tests/
|   |-- scripts/
|   |-- requirements.txt
|   |-- requirements-liveness.txt
|
|-- frontend/
|   |-- src/
|   |   |-- components/
|   |   |-- App.jsx
|   |   |-- authApi.js
|
|-- ml/
|-- ml_outputs/
|-- sample_documents/
|-- documentation/
|-- FACE_VERIFICATION.md
|-- WINDOWS_SETUP.md
|-- README.md
```

## Current Limitations

- Facial similarity thresholds have not been validated.
- Blink detection does not guarantee genuine liveness.
- Replay and deepfake resistance are not established.
- The attack classifier has limited detection sensitivity.
- Document authenticity cannot be established without issuer records.
- Review priority is heuristic, not a calibrated fraud probability.
- Biometric verification requires manual review.
- Saved verification history and complete webcam comparison require
  additional end-to-end validation.
- The application has not undergone a production security audit.

## Development Roadmap

- [x] Document preprocessing and OCR
- [x] Document tampering analysis
- [x] Experimental deep learning attack indicator
- [x] Face detection and facial similarity
- [x] Blink-based liveness screening
- [x] Direct webcam recording
- [x] Authenticated verification APIs
- [x] Database-backed verification results
- [x] Automated backend testing
- [ ] Validate facial similarity thresholds
- [ ] Improve attack detection sensitivity
- [ ] Advanced presentation attack detection
- [ ] Randomized liveness challenges
- [ ] Comprehensive integration testing
- [ ] GitHub Actions CI pipeline
- [ ] Docker containerization
- [ ] PostgreSQL migration
- [ ] Cloud deployment
- [ ] Production privacy and security improvements

## Documentation

- [Face Verification and Liveness](FACE_VERIFICATION.md)
- [System Architecture](documentation/ARCHITECTURE.md)
- [Dataset and Model](documentation/DATASET_AND_MODEL.md)
- [API Documentation](documentation/API.md)
- [Testing Documentation](documentation/TESTING.md)
- [Limitations and Future Scope](documentation/LIMITATIONS_AND_FUTURE_SCOPE.md)
- [Demo Guide](documentation/DEMO_GUIDE.md)

Some original documentation describes earlier development milestones.
This README reflects the latest implemented features and recorded tests.

## Contributors

This project was originally developed collaboratively as a university
mini-project.

- **Komal** - Face verification, liveness detection, biometric APIs,
  webcam integration, testing and portfolio maintenance.
- **Riddhima Pandey** - Document screening, OCR, tampering analysis,
  machine learning, authentication, database foundation and initial
  frontend development.

Original collaborative repository:
https://github.com/aikohacks/FakeIdentityScreening

The original development history and team contributions are preserved.

## Model Credits

- YuNet and SFace: OpenCV Zoo
- Face Landmarker: Google MediaPipe
- MobileNetV2: Experimental project-trained attack indicator
- FantasyID: Dataset used in the original model development protocol

Third-party model and dataset redistribution terms are subject to review.
The original dataset is not included.

## Disclaimer

IdentityGuardAI is an educational research prototype. It does not
certify document authenticity, establish identity or guarantee fraud
detection. Use synthetic or appropriately authorized test data only.

