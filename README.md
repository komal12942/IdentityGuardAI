# IdentityGuard AI — AI-Based Fake Identity and Document Screening System

CPU-only document screening workbench: FastAPI + SQLite backend, React/Vite
frontend, and a trained MobileNetV2 exported to ONNX.

The system extracts document text (Tesseract OCR), measures tampering
indicators (ELA, noise, blockiness, local anomalies), scores an **experimental**
attack indicator with the trained model, and combines those outputs into a
**transparent review-priority triage**.

> **No module in this project issues an authenticity verdict.** Nothing is
> labelled "genuine" or "forged". Every output is a screening aid that needs a
> qualified human and the issuing authority's records.

---

## 1. What works today

| Area | Status | Notes |
|---|---|---|
| Registration / login / JWT sessions | Working | SQLite-backed, hashed passwords (Argon2), 1-hour tokens |
| Upload + preprocessing | Working | JPG/PNG, ≤10 MB, orientation, resize, denoise |
| OCR + field extraction | Working | Requires the Tesseract binary; returns structured fields + confidence |
| Tampering indicators | Working | ELA, noise, blockiness, edge/saturation, local anomaly regions |
| Experimental attack indicator | Working | MobileNetV2 → ONNX Runtime, threshold 0.764894 |
| Review-priority triage (decision support) | Working | Transparent rule weights, fully explained, not a model |
| Results persistence + history + delete | Working | `screenings`, `ocr_results`, `tampering_analyses`, `attack_indicators`, `risk_assessments` |
| Dashboard statistics | Working | Computed from stored rows, never hardcoded |
| Record preview | Working | The uploaded original is kept per document row and served from `/api/v1/screenings/<id>/document`, so a record always previews its own file |
| Screening results page | Working | Preview, OCR fields, tampering, model score, module statuses |
| Reports | Working | Printable screening report + CSV summary from persisted records |
| Sample-document gallery | Working | Five synthetic cards, served inline by the backend |
| Face verification / liveness | **Future scope** | No model, no endpoint, no score |
| Document authenticity scoring | **Not attempted** | Requires an issuer database and a validated decision system |

---

## 2. Windows 11 setup (Command Prompt)

Prerequisites:

1. **Python 3.11 or 3.12** (64-bit) — tick *Add python.exe to PATH*.
2. **Node.js 20+**.
3. **Tesseract OCR** — the UB Mannheim build, default path
   `C:\Program Files\Tesseract-OCR\tesseract.exe`. The backend auto-detects it;
   otherwise set `TESSERACT_CMD` (see §7).

```cmd
cd /d C:\Users\<you>\IdentityGuardAI
py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
pip install pytest
```

Create `backend\.env` with a 32+ character secret (the app refuses to start
without it):

```cmd
powershell -NoProfile -Command "'JWT_SECRET=' + [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')" > backend\.env
type backend\.env
```

Install and start the frontend:

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\frontend
npm install
npm run dev
```

---

## 3. Running the application

Three terminals, left open:

```cmd
:: 1) backend
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

```cmd
:: 2) frontend
cd /d C:\Users\<you>\IdentityGuardAI\frontend
npm run dev
```

```cmd
:: 3) checks
curl.exe -s http://127.0.0.1:8000/health
```

Open <http://localhost:5173>, create an account, sign in.
The API docs are at <http://127.0.0.1:8000/docs>.

On first start the backend creates `backend\identityguard.db` and every table
(including `attack_indicators` and `risk_assessments`). No migration is needed.

The ONNX model is loaded from
`ml_outputs\checkpoints\baseline_mobilenetv2_224\model.onnx` by default
(resolved from the repository root). Override with `ML_MODEL_PATH` in
`backend\.env`; a missing model never breaks screening — it degrades to
`attack_indicator.status = unavailable` and adds a remark.

---

## 4. Verifying a real screening end to end

```cmd
cd /d C:\Users\<you>\IdentityGuardAI
curl.exe -s -X POST http://127.0.0.1:8000/auth/register -H "Content-Type: application/json" -d "{\"full_name\":\"Demo Operator\",\"email\":\"demo@example.com\",\"password\":\"Password123!\"}"

curl.exe -s -X POST http://127.0.0.1:8000/auth/login -H "Content-Type: application/json" -d "{\"email\":\"demo@example.com\",\"password\":\"Password123!\"}" > login.json

for /f "usebackq delims=" %T in (`powershell -NoProfile -Command "(Get-Content login.json -Raw | ConvertFrom-Json).access_token"`) do set TOKEN=%T

curl.exe -s -X POST http://127.0.0.1:8000/api/v1/screenings -H "Authorization: Bearer %TOKEN%" -F "file=@C:\Users\<you>\IdentityGuardAI\sample_documents\synthetic_id_clean.jpg;type=image/jpeg" -F "document_type=Identity Document" > screening.json

powershell -NoProfile -Command "$r = Get-Content screening.json -Raw | ConvertFrom-Json; $r | Select-Object id,status,result,risk_score | Format-List; $r.attack_indicator | Format-List status,score,threshold,above_threshold; $r.risk_assessment | Select-Object level,score,label,recommendation | Format-List"
```

What you should see (values vary slightly by machine):

- `status` — `Completed` when Tesseract is installed (otherwise `Failed`, with
  an OCR remark; the other modules still run and are saved).
- `risk_score` — always `NULL`: the AI modules never write the official score.
- `attack_indicator` — `status: ok`, `score` between 0 and 1,
  `threshold: 0.764894`, `above_threshold: true/false`.
- `risk_assessment` — `level` `low` / `medium` / `high`, an integer score, the
  per-module contributions and the recommendation.

On the reference synthetic clean card in this workspace the model scored
`0.1399` (below threshold) and the triage returned `medium (55)` because the
tampering module flagged potential anomalies and OCR was unavailable in the
Linux test sandbox — exactly the kind of explainable output the panel shows.

History, statistics and deletion:

```cmd
curl.exe -s http://127.0.0.1:8000/api/v1/screenings -H "Authorization: Bearer %TOKEN%"
curl.exe -s http://127.0.0.1:8000/api/v1/screenings/stats -H "Authorization: Bearer %TOKEN%"
curl.exe -s -X DELETE http://127.0.0.1:8000/api/v1/screenings/1 -H "Authorization: Bearer %TOKEN%"
```

Sample collection (public, read-only, synthetic only):

```cmd
curl.exe -s http://127.0.0.1:8000/api/v1/samples
curl.exe -s -o sample.jpg http://127.0.0.1:8000/api/v1/samples/synthetic_id_clean.jpg
```

---

## 5. Verifying the frontend visually

1. Both servers running, browser at <http://localhost:5173>. The frontend calls
   the API through Vite's same-origin proxy (`/api`, `/auth`, `/api/v1/health`
   → `127.0.0.1:8000`), so no host or port is hardcoded in the client.
2. Sign in (or register). The dashboard shows four cards computed from your own
   records: total screenings, completed screenings, documents awaiting human
   review (medium + high priority) and potential tampering anomalies. Every
   value is a database query — all zero on a fresh account is real data.
3. **Document Screening** → drop a file, or pick a card under *Synthetic sample
   documents* → **Use this sample** → choose a document type → **Start
   screening**.
4. The workflow opens **Screening Results**: status, review priority, tampering
   assessment and attack-indicator badges; the document preview (for samples and
   files selected in this session); module status rows; the 0–100 review gauge;
   tampering evidence; extracted fields with per-field confidence; and the
   experimental attack-indicator score, threshold, sensitivity 28.1% /
   specificity 95.8%.
5. **Fraud & Risk Intelligence** shows the priority distribution, level
   thresholds and the published rule weights, plus the selected screening's
   component breakdown and the recommendation.
6. **Screening History** lists persisted records with search, status and review
   filters. **Open** re-reads the detail from SQLite; the trash button asks for
   confirmation and deletes the record with its child rows.
7. **Reports** builds a printable report from a stored screening (or exports the
   summary as CSV) using only persisted data. `Ctrl+P` hides the navigation and
   prints the report sheet.
8. Narrow the window to tablet/mobile width — the sidebar becomes a drawer, the
   panels stack and the tables scroll horizontally.

---

## 6. Tests

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -m pytest tests -q

cd /d C:\Users\<you>\IdentityGuardAI\frontend
npm run lint
npm run build
```

Results from this workspace (Linux, CPU only, Tesseract 5.4.1):

- `243 passed` — includes the real-Tesseract tests, the sample-document
  regression suite (`tests/test_sample_documents.py`) and the record-preview
  suite (`tests/test_document_preview.py`). On a machine without the Tesseract
  binary the OCR-dependent tests skip automatically.
- `npm run lint` — clean (one exhaustive-deps warning in the session-restore
  effect; no errors).
- `npm run build` — succeeds (≈325 kB JS, ≈37 kB CSS).
- Live API smoke test against a running server passed: register → login →
  sample list → screening (real ONNX model) → history → stats → detail →
  delete → 404.

See [documentation/TESTING.md](documentation/TESTING.md) for the full picture,
including what is *not* covered.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: JWT_SECRET is missing or too short` | Create `backend\.env` (§2) |
| `OCR failed: Tesseract executable was not found` | Install Tesseract, or `set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` |
| `attack_indicator.status = unavailable` / "ONNX Runtime is not installed" | `pip install onnxruntime` in `.venv`, restart |
| "model not found at …" | Keep `ml_outputs\...\model.onnx`, or set `ML_MODEL_PATH` |
| Frontend: "Cannot connect to backend" | Start the backend on port 8000; the Vite proxy (`vite.config.js`) forwards to it |
| API on another host/port | Set `VITE_BACKEND_ORIGIN` (proxy target) or `VITE_API_URL` (absolute API base) before `npm run dev` |
| "API offline" pill | `curl.exe -s http://127.0.0.1:8000/api/v1/health` — the pill reads that endpoint |
| Sample previews blank | Backend must be running; images are served through the same proxy at `/api/v1/samples/<file>` |
| Port 8000 busy | `netstat -ano \| findstr :8000`, then `taskkill /PID <pid> /F` |
| `%TOKEN%` prints literally | In a `.bat` file use `%%T` |
| Sample gallery empty | Run `python backend\scripts\make_sample_documents.py` |

---

## 8. Project layout

```
backend/
  app/
    ai_modules/       preprocessing, ocr, tampering, attack_indicator, decision_support
    database/         models, crud, analytics, connection, init_db
    routes/           screening, tampering, samples
    services/         screening_service (the workflow)
    auth.py, main.py
  scripts/            make_sample_documents.py
  tests/              pytest suite (243 tests)
  uploads/            stored originals, one folder per user/document (gitignored)
  sample_id.jpg       legacy single sample used by tests
frontend/
  src/App.jsx         workspace shell and pages
  src/components/     SampleGallery, ScreeningFindings, ReviewPriorityCard
  src/authApi.js      typed-ish API client (fetch)
ml/
  identityguard_ml/   manifest, split, checks, training, preprocessing
  scripts/            build_manifest, freeze_split, train_baseline, export_onnx
ml_outputs/           checkpoint, ONNX export, manifests, splits, reports (gitignored)
sample_documents/     five synthetic cards + samples.json (served by the API)
documentation/        architecture, dataset/model, API, testing, limits, demo
```

---

## 9. Documentation index

| Document | Contents |
|---|---|
| [documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md) | Components, request flow, data model, design decisions |
| [documentation/DATASET_AND_MODEL.md](documentation/DATASET_AND_MODEL.md) | FantasyID protocol, split, training, ONNX export, validation metrics |
| [documentation/API.md](documentation/API.md) | Every endpoint, payloads, status codes, curl examples |
| [documentation/TESTING.md](documentation/TESTING.md) | Test inventory, results, gaps |
| [documentation/LIMITATIONS_AND_FUTURE_SCOPE.md](documentation/LIMITATIONS_AND_FUTURE_SCOPE.md) | What is not proven, and what comes next |
| [documentation/DEMO_GUIDE.md](documentation/DEMO_GUIDE.md) | A 7-minute live demonstration script |

---

## 10. Honest limitations

- The attack indicator was validated on **one internal split of one
  manipulation family** (face-text edits): sensitivity **28.1%**, specificity
  **95.8%**, ROC-AUC 0.738, PR-AUC 0.857 at threshold 0.764894. It misses
  roughly seven of ten manipulations.
- No ground truth is available for the demo cards, and none is claimed.
- The review priority is a fixed-weight heuristic, not a calibrated model.
- The FantasyID dataset is **not** redistributed in this repository; only
  manifests and derived artefacts are kept under `ml_outputs/`.
- Local anomaly regions are compared within local edge-density strata, so
  ordinary printed text is no longer reported as an anomaly (the clean sample
  returns no regions). A heavily compressed phone capture still yields a few
  low-score regions, and the synthetic tone/blur edit in
  `synthetic_id_edited.jpg` is not localised by that statistic. Nothing here is
  a validated accuracy figure: there is no labelled evaluation set for the
  tampering module.
- OCR field mapping is label-driven with a one-character tolerance inside long
  labels; a field whose label is unreadable stays missing instead of being
  guessed.
- Camera capture works in the browser, but there is no face-matching or
  liveness module behind it.

## Face Verification and Liveness
See [Face Verification Documentation](FACE_VERIFICATION.md).
