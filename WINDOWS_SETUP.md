# IdentityGuard AI - Windows 11 Setup and Verification (CMD)

> **Update (v1.1).** `README.md` is now the primary guide and covers the
> review-priority triage, the sample-document gallery and the delete endpoint.
> This file remains a copy-paste walkthrough for the transfer package; where the
> two differ, follow `README.md`. New endpoints since v1.0:
>
> - `GET /api/v1/samples` and `GET /api/v1/samples/{file}` (public, synthetic)
> - `DELETE /api/v1/screenings/{id}`
> - `GET /api/v1/screenings/stats` now also returns `review_by_level`,
>   `high_review`, `medium_review`, `low_review`, `attack_above_threshold`
> - screening responses now include `risk_assessment` (score, level, findings,
>   components, recommendation) and history rows include `review_level` /
>   `review_score`

This package is the complete updated project, including the exported ONNX model:

```
backend\app\ai_modules\attack_indicator.py
ml\scripts\export_onnx.py
ml_outputs\checkpoints\baseline_mobilenetv2_224\model.onnx
ml_outputs\checkpoints\baseline_mobilenetv2_224\model.onnx.meta.json
```

All commands below are for **Command Prompt (cmd.exe)**, run one block at a time.
Replace `C:\Users\<you>\IdentityGuardAI` with the folder you extract into.
PowerShell is only used where CMD cannot parse JSON; those lines are labelled.

---

## 1. Prerequisites

Install these first (all 64-bit):

1. **Python 3.11 or 3.12**
   - <https://www.python.org/downloads/windows/>
   - Tick **"Add python.exe to PATH"** in the installer.
   - Check: `py -3 --version`
2. **Node.js 20 or newer** (LTS is fine)
   - <https://nodejs.org/en/download>
   - Check: `node --version` and `npm --version`
3. **Tesseract OCR** (required by the existing OCR module)
   - <https://github.com/UB-Mannheim/tesseract/wiki> (the `tesseract-ocr-w64-setup-*.exe` build)
   - Install to the default `C:\Program Files\Tesseract-OCR\`.
   - The backend auto-detects `C:\Program Files\Tesseract-OCR\tesseract.exe`.
     If you install elsewhere, set `TESSERACT_CMD` (see Troubleshooting).
   - Check: `"C:\Program Files\Tesseract-OCR\tesseract.exe" --version`
   - Without Tesseract the OCR module fails and every screening ends `Failed`
     (the attack indicator still works, but you want the full pipeline green).
4. Optional: **curl** - Windows 10/11 already ships `curl.exe`. Use `curl.exe`,
   not `curl`, so PowerShell aliases cannot hijack it.

No GPU, no internet model download, and no retraining are needed: the trained
weights and the exported ONNX graph are inside this archive.

---

## 2. Extract

Extract `IdentityGuardAI_updated.zip` so the tree looks like this:

```
C:\Users\<you>\IdentityGuardAI\
    backend\
    frontend\
    ml\
    ml_outputs\
    sample_documents\
    documentation\
    WINDOWS_SETUP.md
```

Do **not** rename or move `ml_outputs`: the backend resolves the model from the
repository root by default (`ml_outputs\checkpoints\baseline_mobilenetv2_224\model.onnx`).

---

## 3. Backend: create the virtual environment and install

```cmd
cd /d C:\Users\<you>\IdentityGuardAI
py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
pip install pytest
```

`backend\requirements.txt` already pins `onnxruntime` (the attack indicator uses
it) and `httpx` (needed by the FastAPI test client).

Check the model is loadable before starting anything:

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -c "from app.ai_modules.attack_indicator import analyze_attack_indicator as a; r=a(open('sample_id.jpg','rb').read()); print(r.status, r.score, r.threshold, r.above_threshold, r.error)"
```

Expected output (numbers can differ in the last digits between ONNX Runtime builds):

```
ok 0.115344 0.764894 False None
```

`ok ... False None` means: model loaded, score below the validation threshold,
no error. If you see `unavailable`, the model path or `onnxruntime` is wrong.

---

## 4. Configure JWT_SECRET

`app\auth.py` refuses to start without a 32+ character secret. It reads
`backend\.env`, so create that file once.

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
powershell -NoProfile -Command "'JWT_SECRET=' + [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')" > .env
type .env
```

`type .env` must print `JWT_SECRET=` followed by 64 hex characters.
(`backend\.env` is intentionally not in the archive and must never be committed.)

---

## 5. Backend tests

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -m pytest tests -q
```

Expected with Tesseract installed:

```
203 passed
```

The suite includes the new `tests\test_attack_indicator.py` (model-unavailable
behaviour, independent persistence, and a real-model scoring test that runs
because `model.onnx` ships with the project).

If you see exactly one failure in `test_screening_api.py::test_successful_screening_is_saved_and_listed`,
OCR could not run - confirm step 1.3 (`TESSERACT_CMD`).

---

## 6. Start the backend

Leave this window open and running:

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Wait for `Uvicorn running on http://127.0.0.1:8000`.

On first start it creates `backend\identityguard.db` and all tables, including
the new `attack_indicators` table. No migration is needed.

Sanity check in a **second** window:

```cmd
curl.exe -s http://127.0.0.1:8000/health
```

Expected: `{"status":"healthy","application":"AI-Based Fake Identity and Document Screening System"}`

---

## 7. Frontend: install and start

In a **third** window (leave it running):

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\frontend
npm install
npm run dev
```

Wait for `Local: http://localhost:5173/`.
Open <http://localhost:5173> in the browser (keep the host as `localhost` or
`127.0.0.1` - CORS in `app\main.py` allows exactly those two origins on port 5173).

---

## 8. Verify the real screening endpoint and the attack indicator

Open a **fourth** CMD window. The backend must still be running.

**8.1 Register a user** (201 expected; `409 Email already registered` means skip to 8.2):

```cmd
curl.exe -s -X POST http://127.0.0.1:8000/auth/register -H "Content-Type: application/json" -d "{\"full_name\":\"Test User\",\"email\":\"tester@example.com\",\"password\":\"Password123!\"}"
```

**8.2 Log in and keep the token:**

```cmd
cd /d C:\Users\<you>\IdentityGuardAI
curl.exe -s -X POST http://127.0.0.1:8000/auth/login -H "Content-Type: application/json" -d "{\"email\":\"tester@example.com\",\"password\":\"Password123!\"}" > login.json

for /f "usebackq delims=" %T in (`powershell -NoProfile -Command "(Get-Content login.json -Raw | ConvertFrom-Json).access_token"`) do set TOKEN=%T

echo %TOKEN%
```

`echo %TOKEN%` must print a long `eyJ...` string. (Inside a saved `.bat` file,
write `%%T` instead of `%T`.)

**8.3 Screen the bundled sample document:**

```cmd
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/screenings -H "Authorization: Bearer %TOKEN%" -F "file=@C:\Users\<you>\IdentityGuardAI\backend\sample_id.jpg;type=image/jpeg" -F "document_type=Identity Document" > screening.json
```

**8.4 Show the important fields:**

```cmd
powershell -NoProfile -Command "$r = Get-Content screening.json -Raw | ConvertFrom-Json; $r | Select-Object id,status,result,risk_score | Format-List; $r.attack_indicator | Format-List status,score,threshold,above_threshold"
```

Expected for `backend\sample_id.jpg`:

```
status          : Completed
result          : potential_anomalies        (or no_significant_anomalies / analysis_inconclusive)
risk_score      :                            (empty - no risk module)

status          : ok
score           : 0.115344
threshold       : 0.764894
above_threshold : False
```

Key points to check:

- `attack_indicator.status` is `ok` and `score` is roughly `0.115` (below `0.764894`).
- `status` is `Completed` (proves OCR + tampering succeeded and ML never changes it).
- `risk_score` is empty (unchanged behaviour).
- Full payload if you want to inspect everything:

```cmd
powershell -NoProfile -Command "Get-Content screening.json -Raw | ConvertFrom-Json | ConvertTo-Json -Depth 6"
```

**8.5 Confirm it was persisted independently** (replace `1` with the `id` printed above):

```cmd
curl.exe -s http://127.0.0.1:8000/api/v1/screenings/1 -H "Authorization: Bearer %TOKEN%"
```

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
..\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('identityguard.db'); print(c.execute('select id, screening_id, status, score, threshold, above_threshold from attack_indicators').fetchall())"
```

Expected: one row such as `(1, 1, 'ok', 0.115344, 0.764894, 0)`.

**8.6 Prove graceful degradation** (model missing must not break screening).
Stop the backend with `CTRL+C`, then:

```cmd
cd /d C:\Users\<you>\IdentityGuardAI\backend
set ML_MODEL_PATH=C:\nonexistent\model.onnx
..\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Repeat 8.2 and 8.3 and check:

```
status                      : Completed
attack_indicator.status     : unavailable
remarks                     : Attack indicator unavailable: Attack-indicator model not found at C:\nonexistent\model.onnx. ...
```

To restore normal behaviour, close that window (the `set` only affects that
session) or run `set ML_MODEL_PATH=` before restarting.

---

## 9. Verify the frontend visually

1. Both servers running (steps 6 and 7), browser at <http://localhost:5173>.
2. Register or log in with `tester@example.com` / `Password123!` (or any account
   you created in the UI).
3. Open **Document Screening** in the left sidebar.
4. Drop `C:\Users\<you>\IdentityGuardAI\backend\sample_id.jpg` into
   "Drop your identity document" and click **Start Screening**.
5. In the right-hand **AI Analysis Engine** panel, the module rows should read:
   - `OCR Text Extraction` - **Completed** (teal) - blank/"no text" is fine for this synthetic image
   - `Tampering Detection` - one of "No significant anomalies" / "Potential anomalies - review suggested" / "Inconclusive"
   - `Attack Indicator (Experimental)` - **Below threshold** (amber tag) - this is the new row
   - `Document Authenticity` - Not available (unchanged)
   - `Review priority` - rule-based triage score with its component weights
6. Below the rows, four/five info boxes appear. The new one reads:

   > Attack indicator score 0.115 (validation threshold 0.765) is below the validation threshold, which does NOT show that the document is authentic or unaltered. Experimental screening aid only. The trained model produces an attack indicator for the face-text manipulation family it was trained on; a score at or above the validation threshold is a prompt for human review, not proof that a document was altered. Validation sensitivity was only 28.1% at 95.8% specificity, so most manipulations are missed: a score below the threshold does not show that a document is authentic or safe.

7. The first info box shows `sample_id.jpg - Completed`.
8. Open **History** - the new screening is listed; reopening it shows the same
   attack-indicator text (it is read back from the database).
9. Check the unavailable state in the UI: stop the backend, restart it with
   `set ML_MODEL_PATH=C:\nonexistent\model.onnx` (step 8.6), reload the page,
   screen the same file again. The row must show **Unavailable**, the info box
   must start with "Attack indicator unavailable.", and the screening must still
   be `Completed`.
10. Narrow the window to roughly tablet width - the new row and info box should
    wrap like the existing modules (no overflow).

The tag is deliberately always amber: a below-threshold score is never shown as
a green/success state, because it is not proof of authenticity.

---

## 10. Optional: re-export the ONNX model

Not needed - `model.onnx` is included - but for reproducibility in your `ml_env`:

```cmd
cd /d C:\Users\<you>\IdentityGuardAI
ml_env\Scripts\python.exe ml\scripts\export_onnx.py --overwrite
```

The script reloads the frozen checkpoint (no retraining, no test-set access),
re-exports opset 17 with a fixed 224x224 input and dynamic batch axis, then
verifies PyTorch vs ONNX Runtime parity on random inputs and on
`backend\sample_id.jpg`, plus backend-preprocessing equality. It rewrites
`model.onnx` and `model.onnx.meta.json` only if every gate passes.
Requires `torch`, `torchvision`, `onnx` and `onnxruntime` in that environment.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: JWT_SECRET is missing or too short` | Create `backend\.env` (step 4) with a 32+ character value |
| `OCR failed: Tesseract executable was not found` | Install Tesseract (step 1.3) or `set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` before starting the backend |
| `attack_indicator.status = unavailable` with "ONNX Runtime is not installed" | `pip install onnxruntime` inside `.venv`, restart the backend |
| `... model not found at ...` | Keep `ml_outputs\...\model.onnx` in place, or set `ML_MODEL_PATH` (relative paths resolve from the repo root) |
| Frontend shows "Cannot connect to backend" | Backend must be on port 8000; Vite proxies `/api`, `/auth` and `/api/v1/health` to it (`frontend\vite.config.js`) |
| Backend on another port | Start the frontend with `set VITE_BACKEND_ORIGIN=http://127.0.0.1:8001` |
| Port 8000 already in use | `netstat -ano \| findstr :8000` then `taskkill /PID <pid> /F`, or run uvicorn with `--port 8001` and set `VITE_BACKEND_ORIGIN` |
| `npm install` fails | Node 20+, then `npm cache clean --force` and retry; the lockfile is included, `npm ci` also works |
| `curl` prints `%TOKEN%` literally | You are in a script: use `%%T` and run `setlocal enabledelayedexpansion` |
| 401 on 8.3 | The token expires after 1 hour - repeat 8.2 |
| Antivirus/SmartScreen blocks the zip | Unblock the file properties, or extract with Explorer's "Extract All" |

---

## 12. Scope and limitations (please keep these in the UI-facing text)

- The ONNX model is an **experimental attack indicator**, not a genuine/forged
  classifier. It was trained on one internal split of the *face-text*
  manipulation family; other edit types were never in its training data.
- Validation metrics at the saved threshold `0.7648935317993164`: sensitivity
  **28.13%**, specificity 95.83%, precision 93.10%, ROC-AUC 0.738, PR-AUC 0.857.
  It misses about seven of every ten manipulations.
- A score below the threshold is **not** proof of authenticity, and a score above
  it is a review prompt, not a finding.
- The official and custom test sets were never loaded or evaluated; the locked
  evaluation protocol and the checkpoint are unchanged.
- The attack indicator never modifies `Screening.status`, `Screening.result`,
  `Screening.risk_score` or the tampering assessment.
- EXIF orientation is not applied during preprocessing, matching how training
  loaded images. Phone photos with a rotation flag may therefore be scored on a
  rotated image.
- `ml_outputs\` is gitignored. The model files are included in this ZIP, but
  `git clean -fdx` in a fresh clone will not restore them - keep this archive.
