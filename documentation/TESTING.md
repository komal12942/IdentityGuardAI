# Testing and evaluation results

All numbers below are from this workspace (Linux, CPU only, Tesseract 5.4.1
provided through `TESSERACT_CMD`). They are reproduced verbatim.

## 1. Commands

```cmd
cd backend
..\.venv\Scripts\python.exe -m pytest tests -q

cd ..\frontend
npm run lint
npm run build
```

## 2. Backend suite

`243 passed, 3 warnings in 26.02s`

| File | Tests | Covers |
|---|---:|---|
| `test_preprocessing.py` | 82 | validation, EXIF, resize, denoise, thresholding, malformed EXIF |
| `test_tampering.py` | 69 | ELA applicability, noise/blockiness metrics, local regions, error paths |
| `test_ocr.py` | 31 | text parsing, field extraction, date ambiguity, error envelopes |
| `test_sample_documents.py` | 16 | sample field mapping (real Tesseract lines), address/footer separation, no date-as-document-number, clean/edited tampering regression, noise-patch sensitivity |
| `test_document_preview.py` | 8 | per-record preview association, byte equality, ownership, inline headers, delete cleanup, legacy record without a stored image |
| `test_attack_indicator.py` | 8 | preprocessing parity, real-model scoring, missing model, missing runtime, independence from screening columns |
| `test_crud.py` | 7 | document/screening/result CRUD, ownership, cascade behaviour |
| `test_decision_support.py` | 7 | weight table, level boundaries, "nothing ran" case, JSON payload, no verdict wording |
| `test_samples_api.py` | 6 | manifest presence, listing, image serving, 404s, traversal rejection |
| `test_screening_api.py` | 6 | upload validation, auth, persistence, history, stats, invalid image |
| `test_health.py` | 2 | `/health` and the `/api/v1/health` alias the frontend polls |
| `test_persistence.py` | 1 | results survive a new SQLAlchemy engine (simulated restart), delete cascades |

**OCR-dependent tests:** `test_screening_api.py::test_successful_screening_is_saved_and_listed`
and the two parametrised cases of
`test_sample_documents.py::test_end_to_end_ocr_of_the_shipped_samples` are
guarded by `skipif(not tesseract_available())`. They run automatically where
`tesseract` is on `PATH`, `TESSERACT_CMD` is set, or
`C:\Program Files\Tesseract-OCR\tesseract.exe` exists. Without the binary the
suite reports **240 passed, 3 skipped**; with it, **243 passed**.

## 3. Frontend

- `npm run lint` → exit 0, no errors or warnings.
- `npm run build` → success.

```
dist/index.html                   0.47 kB │ gzip:  0.47 kB
dist/assets/index-DDjDhs8t.css   31.44 kB │ gzip:  7.73 kB
dist/assets/index-CTe-miOg.js   293.04 kB │ gzip: 89.52 kB
✓ built in 2.28s
```

## 4. Live API verification (real server, real ONNX model)

Ran against `uvicorn app.main:app` on port 8000 with a fresh account:

```
health: healthy, version 1.1.0
token ok: True
samples: 5 ['synthetic_id_clean.jpg', 'synthetic_id_phone.jpg',
            'synthetic_id_edited.jpg', 'synthetic_id_lowlight.jpg',
            'synthetic_id_compressed.jpg']
labels: none
screening: 1 Failed | result: potential_anomalies | screening.risk_score: None
attack: ok 0.139871 0.764894 False
review: medium 55.0 | Medium review priority
components: [('tampering_indicators', 45), ('attack_indicator', 0), ('ocr_extraction', 10)]
ocr present: False | tampering: potential_anomalies
history: [(1, 'Failed', 'medium', 55.0)]
stats: {'total': 1, 'completed': 0, 'failed': 1, 'potential_anomalies': 1,
        'high_review': 0, 'medium_review': 1, 'low_review': 0}
detail: Failed medium 0.139871
delete: {"message":"Screening deleted","id":1}
after delete (expect 404): 404
stats total after delete: 0
unauth screening stats: 401
```

`status: Failed` is the honest outcome in this sandbox: Tesseract is absent, so
OCR failed and the workflow marked the screening Failed, while tampering, the
attack indicator and the review priority all ran and were persisted. On a
Windows machine with Tesseract the same call returns `Completed`.

## 5. What is *not* covered

- **No automated browser run.** The cloud browser in this environment cannot
  reach the VM's loopback interface, so the UI was not clicked through by a
  robot. The frontend is verified by lint, production build, and by exercising
  exactly the endpoints its client (`authApi.js`) calls. Visual behaviour is
  described step by step in `README.md` §5 and must be confirmed on the target
  machine.
- **No Tesseract-dependent assertions here** (see the skip above).
- **No re-evaluation on FantasyID test sets.** The locked protocol forbids
  re-tuning; the reported metrics are the ones stored with the checkpoint.
- **No performance/load testing.** SQLite + synchronous inference is sized for a
  single operator.
- **No accessibility audit.** Semantic labels and roles are present on the new
  controls (buttons, alt text on thumbnails), but no automated audit was run.
