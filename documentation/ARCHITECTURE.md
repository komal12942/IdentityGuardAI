# Architecture and workflow

## 1. System shape

```
┌────────────────────────────┐   same-origin /api /auth proxy     ┌─────────────────────────────┐
│ React 19 + Vite (5173)     │ ──────────────────────────────────▶ │ FastAPI (8000)              │
│  App.jsx  (workspace shell)│ ◀────────────────────────────────── │  routes/  auth, screening,  │
│  components/               │        bearer JWT (sessionStorage)  │           tampering, samples │
│   ScreeningInsights.jsx    │                                     │  services/screening_service │
└────────────────────────────┘                                     └──────────────┬──────────────┘
                                                                                  │
                                          ┌───────────────────────────────────────┼───────────────────────┐
                                          ▼                                       ▼                       ▼
                                 ai_modules/ (pure Python)                 SQLite (backend/            ml_outputs/
                                 preprocessing, ocr, tampering,            identityguard.db)          model.onnx
                                 attack_indicator, decision_support                                     + metadata
```

Everything runs on the CPU. There is no broker, no cache server and no
external API call at request time.

## 2. Screening workflow

`app/services/screening_service.py::run_document_screening` is the single entry
point used by `POST /api/v1/screenings`.

```
1. create Document row  →  create Screening row (status "Pending")
2. preprocess_image(bytes)            fails → status "Failed" + 422 to the client
3. process_document(prepared)         OCR + field extraction (Tesseract)
4. analyze_tampering(original bytes)  ELA / noise / blockiness / local anomalies
5. analyze_attack_indicator(bytes)    MobileNetV2 ONNX, threshold 0.764894
6. assess_review_priority(3, 4, 5)    fixed-weight triage, fully explained
7. persist: ocr_results, tampering_analyses, attack_indicators, risk_assessments
8. update Screening: status = Completed iff OCR and tampering both produced
   results; result = tampering assessment; risk_score = NULL
9. return get_screening_detail(...)    the same payload the detail endpoint returns
```

Step 4 and step 5 deliberately run on the **original uploaded bytes**:
preprocessing rescales and denoises, which would destroy the compression
history ELA depends on and change the exact tensor the model was trained on.

Failure policy:

| Failure | Effect on `Screening.status` | Where the user sees it |
|---|---|---|
| Unreadable image | `Failed`, HTTP 422 | error toast |
| Tesseract missing / OCR error | `Failed` | `remarks`, OCR row "Pending", info boxes |
| Tampering module error | `Failed` | `remarks`, tampering panel empty |
| ONNX model or runtime missing | **unchanged** | `attack_indicator.status = unavailable` + remark |
| Unexpected exception | `Failed` | generic remark, full traceback in the server log |

The model can never fail a screening: the attack indicator is wrapped in its
own status envelope and is saved even when it could not run.

## 3. Module contracts

Every AI module returns a status envelope rather than raising on bad input:

| Module | Envelope | Status values |
|---|---|---|
| `preprocessing` | raises `PreprocessingError` (validated at the edge) | — |
| `ocr` | `IdentityOCRResult` | `ok`, `no_text`, `error` |
| `tampering` | `TamperingAnalysisResult` | `ok`, `error` |
| `attack_indicator` | `AttackIndicatorResult` | `ok`, `unavailable`, `error` |
| `decision_support` | `ReviewAssessment` | level `low`, `medium`, `high`, `unavailable` |

Each envelope carries `notice` text that is rendered verbatim in the UI, so a
disclaimer cannot be lost between backend and frontend.

## 4. Data model

```
users ──1:n── auth_sessions
  │
  └──1:n── documents ──1:n── screenings ──1:n── ocr_results
                                        ├──1:n── tampering_analyses
                                        ├──1:n── attack_indicators
                                        ├──1:n── risk_assessments
                                        └──1:n── face_verifications (unused)
```

- `screenings.status` / `result` / `risk_score` — the original columns. Only
  `status` is written by the pipeline; `result` mirrors the tampering
  assessment; `risk_score` stays NULL on purpose.
- `attack_indicators` — its own table so the experimental model output can be
  inspected independently of the official columns.
- `risk_assessments` — holds the review-priority triage: `risk_level`,
  `risk_score` (0–100 heuristic), `fraud_indicators` JSON (findings,
  components, limitations, notice), `findings` text, `recommendation`.
  `document_authenticity` and `tampering_detected` are always NULL: the system
  does not compute either.
- `face_verifications` — the schema exists for future work; nothing writes it.

`Base.metadata.create_all()` in `init_db()` creates every table on startup, so
an existing database from the previous version gains `attack_indicators`
automatically. No migration tool is required.

## 5. Review-priority triage

`app/ai_modules/decision_support.py` is a rules table, not a model:

| Component | Condition | Weight |
|---|---|---|
| tampering | `potential_anomalies` | 45 |
| tampering | `analysis_inconclusive` | 20 |
| tampering | `no_significant_anomalies` | 0 |
| tampering | no result | 10 |
| attack indicator | at/above threshold | 40 |
| attack indicator | below threshold | 0 |
| attack indicator | unavailable | 10 |
| OCR | failed | 10 |
| OCR | no text | 5 |
| OCR | ok | 0 |

Sum, capped at 100 → `low` (<25), `medium` (<60), `high` (≥60). A component that
did not run contributes a small *unknown* weight rather than zero, so silence is
never treated as good news. `WEIGHTS` is exported and returned in the payload.

The recommendation text is level-dependent and never states that a document is
authentic or forged; a low score explicitly says it is not a clearance.

## 6. Frontend structure

- `vite.config.js` — same-origin proxy: `/api`, `/auth` and `/api/v1/health`
  forward to `127.0.0.1:8000` (override with `VITE_BACKEND_ORIGIN`). Because
  pages, fetches and sample images share one origin, there is no hardcoded
  API host to drift out of sync.
- `src/App.jsx` — session handling, navigation shell, and the pages: Dashboard,
  Document Screening, Screening Results, OCR Extraction, Screening History,
  Reports, Fraud & Risk Intelligence, Face Verification (explicit future
  scope), My Profile and Settings. Shared shell components (cards, badges,
  notes, gauge, trend chart, review distribution, upload dropzone, modals,
  toasts) live in the same file.
- `src/components/ScreeningInsights.jsx`
  - `SampleGallery` — loads `/api/v1/samples`, renders thumbnails with loading
    and failure states, fetches the chosen JPEG as a `File` and hands it to the
    upload dropzone.
  - `ScreeningFindings` — extracted fields table, tampering indicators and the
    attack score/threshold/sensitivity. Review priority is rendered by the
    Results page so it is not duplicated.
  - `ReviewPriorityCard` — score, component weights, findings, recommendation,
    notice; reused by the Results and Risk pages.
- `src/authApi.js` — relative `API_URL` plus one `request()` wrapper: JSON or
  FormData, bearer token from `sessionStorage`, unified error messages,
  401 → sign-out.

State that matters: `screeningResult` holds the last detail payload (from a new
screening or from history) and is the single source for the findings panels.

## 7. Design decisions worth knowing

1. **The attack indicator never touches the official columns.** Decided before
   training was integrated and enforced by tests: `Screening.risk_score` is
   NULL and `Screening.result` only carries the tampering assessment.
2. **Attack indicator stored independently** so that "what the model said" can
   be audited, compared and deleted separately from the screening verdict.
3. **Original bytes for tampering and ML, preprocessed image for OCR.** Each
   module gets the representation it was designed for.
4. **Errors are described, not guessed.** ELA is reported as not applicable on
   PNG/BMP/WebP rather than inventing a value.
5. **Disclaimers travel with the payload** (`notices`, per-module `notice`), so
   the UI cannot show a score without its caveat.
6. **Statistics are queries, not constants.** `app/database/analytics.py` is
   the only source for dashboard numbers.
7. **Synthetic samples are labelled as synthetic on the image itself**, and the
   API returns `labels: "none"` so no client can imply ground truth.
