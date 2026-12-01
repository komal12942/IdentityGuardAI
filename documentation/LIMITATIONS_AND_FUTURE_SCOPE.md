# Limitations and future scope

## 1. What this system does not do

- **It does not decide whether a document is genuine or forged.** No module
  produces that verdict, and no field in the database stores it.
  `risk_assessments.document_authenticity` and `tampering_detected` are always
  NULL by design.
- **It does not verify identity.** There is no face matching, no liveness
  detection and no check against an issuer database (NRIC/passport registries).
- **It does not detect manipulation in general.** The trained model covers one
  family (`face_text` edits on FantasyID-style cards).
- **It does not prove integrity of the demo samples.** They are synthetic files
  with no ground truth.

## 2. Model limitations

| Limitation | Consequence |
|---|---|
| Validation sensitivity 28.1% at 95.8% specificity | About 7 of 10 manipulations in its own family are missed |
| Single internal split, no cross-validation | Metrics have no confidence interval; treat them as indicative |
| Trained only on `face_text` | Photo swaps, template edits, print/scan forgeries, generative inpainting are out of distribution |
| Fixed threshold 0.764894 | Chosen for ≥95% specificity, not tuned for F2 or for any operational cost model |
| EXIF orientation ignored | A phone photo carrying a rotation flag is scored on the rotated image |
| Whole-image 224×224 input | Small edits (a single digit) occupy very few pixels |
| ~4% false-positive rate | Some untouched documents will be flagged for review |

## 3. Pipeline limitations

- **OCR quality drives field extraction.** Tesseract struggles with perspective,
  low light, compression artefacts and non-Latin scripts; missing fields are
  reported as `missing`, never as evidence of forgery.
- **ELA needs a JPEG with meaningful compression history.** PNG/BMP/WebP,
  screenshots, resized images and in-memory arrays are reported as
  *inapplicable* rather than guessed.
- **Tampering indicators are global statistics.** They point at regions to look
  at; they cannot localise or explain an edit.
- **Local anomaly regions use an edge-density-stratified baseline.** Each window
  is compared with windows of a similar structural density, so printed text,
  rules and the photo placeholder are no longer reported as anomalies. Measured
  on the shipped samples: clean 0 regions, edited 0, compressed 0, low-light 0,
  phone capture 8 low-score regions (score 3.6–4.9, i.e. just above the 3.5
  z-threshold) caused by its deliberately non-uniform synthetic noise. A real
  injected noise patch on the edited sample is still localised (score 67).
  These counts are measurements, **not** an accuracy claim: no labelled
  tampering evaluation set exists for this module.
- **ELA activity is a whole-image ratio.** Re-compressing a card that contains
  text raises the error level along every glyph edge, so the clean sample also
  reports a high-activity ratio of 0.024 against a 0.01 threshold. The
  assessment therefore stays "potential anomalies" for all five demo cards; the
  ratio does not discriminate them and must not be read as evidence.
- **OCR labels are matched, not invented.** Labels may be preceded by a short
  graphic word ("PHOTO Document No: …"), lose the space inside the label
  ("DocumentNo") or contain one misread character in a label of eight or more
  letters ("Valid Untit"). A date is never reused as a document number, and
  fixture/footer text is excluded from the address. A field whose label cannot
  be read stays missing.
- **Review priority is a fixed-weight heuristic**, uncalibrated against any
  labelled outcome. Changing `WEIGHTS` changes every stored assessment only for
  new screenings; old rows keep their stored values.
- **Synchronous request handling.** A large image blocks the worker while OCR
  and inference run (seconds, CPU only).
- **Single-file SQLite.** No concurrent writers, no row-level security; it is a
  workbench, not a multi-tenant service.
- **No PDF support in the UI flow**, despite the upload box accepting the
  extension for other pages — the screening pipeline expects a single raster
  image.

## 4. Security and privacy limitations

- JWT in `sessionStorage` (not `httpOnly` cookies) — acceptable for a local demo,
  not for a public deployment.
- No rate limiting, no account lockout, no password policy beyond length ≥ 8.
- The uploaded original is written to `backend/uploads/user-<id>/document-<id>/`
  so a record can preview its own file, and it is deleted together with the
  screening. There is no retention policy, no encryption at rest and no
  per-file access control beyond the owner check on the preview endpoint.
- Set `IDENTITYGUARD_UPLOAD_DIR` to move that folder (the test suite points it
  at a temporary directory).
- The dev server proxies `/api`, `/auth` and `/api/v1/health` to the backend, so
  the browser only talks to one origin. Backend CORS still allows exactly
  `localhost:5173` / `127.0.0.1:5173` for clients that call it directly.

## 5. Blockers encountered in this workspace

- **No FantasyID images and no real sample documents are present here.** The
  dataset archive (`datasets/raw/FantasyID.tgz`) is not part of this workspace,
  so no real-document sample could be added and none was fabricated as "real".
  `sample_documents/` contains only clearly-labelled synthetic cards.
- **Tesseract had to be provided by hand.** The container has no root access to
  install it, so verification used a Tesseract 5.4.1 AppImage extracted to
  `/tmp` and pointed at with `TESSERACT_CMD`; the project itself still depends on
  the normal Windows installation described in `WINDOWS_SETUP.md`. On a machine
  without the binary the OCR-dependent tests skip automatically.
- **The cloud browser cannot reach the VM's `127.0.0.1`**, so UI verification
  ran against the dev-server preview hostname, not loopback.

## 6. Future scope

Ordered by value per effort, with an honest estimate of what is unfinished:

| Item | Scope | Effort | Notes |
|---|---|---|---|
| Face verification + liveness | Compare document portrait with a selfie/video frame | 3–5 days | Needs a face embedding model (e.g. ArcFace/InsightFace ONNX), a liveness heuristic, a second threshold calibrated on labelled pairs, and new endpoint + UI. **Not started**: no labelled pair data, no model, no threshold. |
| Issuer-record verification | Check fields against an authority API | External | Requires agreements/credentials; cannot be built in this project. |
| Multi-page PDF | Render pages, screen each | 1 day | Needs `pypdfium2`/`poppler`; schema needs a page index. |
| Calibrated risk model | Learn the triage weights from outcomes | 2–3 days | Requires a labelled outcome log that does not exist yet; current weights must stay documented until then. |
| Better localisation | Visual heatmap overlay of ELA/anomaly regions | 2 days | The heatmap array already exists in the tampering payload; it is not persisted. |
| Model improvements | More manipulation families, calibrated probabilities | Weeks | Requires new data and a new frozen protocol; the current numbers must not be reused. |
| Ops hardening | Postgres, async workers, refresh tokens, audit log | 1 week | Out of scope for a single-operator demo. |

Anything in the first row (face verification) **cannot be delivered by
tomorrow** without inventing a model and thresholds; it is explicitly future
scope and the UI says so instead of pretending to score it.
