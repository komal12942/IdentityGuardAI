# API reference

Base URL: `http://127.0.0.1:8000` (interactive docs at `/docs`).

Authentication is a bearer JWT returned by `/auth/login`. Tokens expire after
one hour and are stored server-side by SHA-256 digest; logout deletes the
session row.

All screening endpoints are scoped to the authenticated user. Another user's
screening is reported as `404`, never `403`.

---

## Health

### `GET /health`

```json
{
  "status": "healthy",
  "application": "AI-Based Fake Identity and Document Screening System",
  "version": "1.1.0"
}
```

### `GET /`

Liveness message, same shape as above without the version.

---

## Authentication

### `POST /auth/register` → `201`

```json
{ "full_name": "Demo Operator", "email": "demo@example.com", "password": "Password123!" }
```

Rules: `full_name` 1–100 chars, valid email, password 8–128 chars.
`409` when the email already exists, `400` when the name is blank,
`422` on schema failure.

Response: `{ "message": "Registration successful", "user": { … } }`

### `POST /auth/login` → `200`

```json
{ "email": "demo@example.com", "password": "Password123!" }
```

Response:

```json
{
  "message": "Login successful",
  "access_token": "eyJ…",
  "token_type": "bearer",
  "user": { "id": 1, "full_name": "…", "email": "…", "phone": "", "organization": "", "created_at": "…" }
}
```

`401` for a bad email or password.

### `GET /auth/me` → `200` (auth)

Current user profile.

### `PUT /auth/profile` → `200` (auth)

```json
{ "full_name": "Demo Operator", "phone": "0123", "organization": "University" }
```

### `POST /auth/logout` → `200` (auth)

Deletes the current session row. `401` if the token is already invalid.

---

## Screenings

### `POST /api/v1/screenings` → `201` (auth)

`multipart/form-data`:

| Field | Type | Notes |
|---|---|---|
| `file` | file | JPEG or PNG, ≤ 10 MB (413 over the limit, 400 empty) |
| `document_type` | text | optional, defaults to `Identity Document` |

The workflow runs synchronously: preprocessing → OCR → tampering → ONNX attack
indicator → review priority, then saves everything.

Response (abridged, real values from a live run):

```json
{
  "id": 1,
  "file_name": "synthetic_id_clean.jpg",
  "file_type": "image/jpeg",
  "file_size": 65861,
  "document_type": "Identity Document",
  "status": "Completed",
  "result": "potential_anomalies",
  "risk_score": null,
  "remarks": null,
  "created_at": "2026-11-30T16:40:00+00:00",
  "completed_at": "2026-11-30T16:40:01+00:00",
  "ocr": {
    "extracted_text": "…",
    "extracted_fields": { "fields": { "name": { "value": "…", "confidence": 0.91, … } }, "missing": [] },
    "confidence_score": 82.5
  },
  "tampering": {
    "assessment": "potential_anomalies",
    "indicators": { "noise_level": 0.0, "blockiness": 0.8, "ela_max_block_score": 2.55, … },
    "details": { "ela": { … }, "local_anomalies": { … }, "warnings": [ … ], "limitations": [ … ] }
  },
  "attack_indicator": {
    "status": "ok",
    "score": 0.139871,
    "threshold": 0.764894,
    "above_threshold": false,
    "details": { "indicators": { "validated_sensitivity": 0.28125, "validated_specificity": 0.958333 }, "model": { … }, "notice": "…" },
    "notice": "…"
  },
  "risk_assessment": {
    "score": 55,
    "level": "medium",
    "label": "Medium review priority",
    "findings": ["…"],
    "components": [
      { "name": "tampering_indicators", "status": "potential_anomalies", "contribution": 45, "note": "…" },
      { "name": "attack_indicator", "status": "below_threshold", "contribution": 0, "note": "…" },
      { "name": "ocr_extraction", "status": "failed", "contribution": 10, "note": "…" }
    ],
    "recommendation": "Manual review is suggested …",
    "notice": "Review priority is a transparent rule-based triage …",
    "document_authenticity": null,
    "tampering_detected": null
  },
  "notices": { "ocr": "…", "tampering": "…", "risk": "…", "attack_indicator": "…" }
}
```

Field semantics:

- `status` — `Completed` only when OCR and tampering both produced results;
  `Failed` otherwise. The attack indicator and review priority are saved either
  way and never change this value.
- `result` — the tampering assessment string, or `null`.
- `risk_score` — always `null`. Kept for schema compatibility and to guarantee
  no automated signal writes the official score.
- `422` when the bytes are not a decodable image (the screening is recorded as
  `Failed` with a remark).

### `GET /api/v1/screenings?limit=100` → `200` (auth)

Newest first, at most 100 rows.

```json
[
  { "id": 1, "document_id": 1, "preview_url": "/api/v1/screenings/1/document",
    "file_name": "synthetic_id_clean.jpg", "document_type": "Identity Document",
    "status": "Completed", "result": "potential_anomalies", "risk_score": null,
    "review_level": "medium", "review_score": 55,
    "created_at": "2026-11-30T16:40:00+00:00" }
]
```

`preview_url` is `null` when no original was stored for that record.

### `GET /api/v1/screenings/stats` → `200` (auth)

Computed from the user's own rows:

```json
{
  "total": 3, "completed": 2, "failed": 1, "pending": 0,
  "potential_anomalies": 2,
  "review_by_level": { "low": 1, "medium": 1, "high": 1, "unavailable": 0 },
  "high_review": 1, "medium_review": 1, "low_review": 1,
  "attack_above_threshold": 0, "attack_available": 3,
  "average_review_score": 38.33, "average_risk_score": null,
  "last_screening_at": "2026-11-30T16:40:00"
}
```

### `GET /api/v1/screenings/{id}` → `200` (auth)

Same payload as the create response, plus `document_id` and `preview_url`
(`/api/v1/screenings/{id}/document`, or `null` when nothing was stored). `404`
for an unknown id or another user's screening.

### `GET /api/v1/screenings/{id}/document` → `200` (auth)

The original image uploaded for that screening, served `inline` with
`X-Content-Type-Options: nosniff`. The file is resolved from the caller's user
id and the screening's own document row — never from a stored or hard-coded
file name — so a record can only return the image uploaded for it. `404` for an
unknown id, another user's screening, or a record with no stored original.

### `DELETE /api/v1/screenings/{id}` → `200` (auth)

Deletes the screening, its `ocr_results`, `tampering_analyses`,
`attack_indicators` and `risk_assessments` rows in one transaction, and removes
the stored original from `backend/uploads/`.

```json
{ "message": "Screening deleted", "id": 1 }
```

`404` when the screening does not belong to the caller.

---

## Sample documents (public, read-only)

Synthetic cards generated by `backend/scripts/make_sample_documents.py`. They
contain no real personal data and carry no ground-truth label.

### `GET /api/v1/samples` → `200`

```json
{
  "collection": "IdentityGuard AI synthetic demo documents",
  "generated_by": "backend/scripts/make_sample_documents.py",
  "disclaimer": "Every file in this folder was drawn from scratch …",
  "labels": "none",
  "count": 5,
  "samples": [
    {
      "id": "synthetic-clean-01",
      "file": "synthetic_id_clean.jpg",
      "title": "Clean synthetic card",
      "category": "clean",
      "description": "…",
      "expected_observations": ["…"],
      "provenance": null,
      "labels": null,
      "url": "/api/v1/samples/synthetic_id_clean.jpg"
    }
  ]
}
```

### `GET /api/v1/samples/{file_name}` → `200`

Returns the image (`image/jpeg` / `image/png`). Only files listed in
`sample_documents/samples.json` are served; anything else, including the
manifest and traversal attempts, is `404`.

---

## Tampering endpoint

### `POST /api/v1/tampering/analyze` (auth)

Runs the tampering module alone on an uploaded image and returns the same
`TamperingResult` payload embedded in screening details. Kept for module-level
demonstrations; the screening endpoint is the normal entry point.

---

## Error format

FastAPI's default:

```json
{ "detail": "Human readable message" }
```

for validation failures `detail` is a list of `{ loc, msg, type }` objects.
The frontend concatenates `msg` values.
