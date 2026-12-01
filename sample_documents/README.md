# Sample documents (synthetic only)

Every file in this folder was **drawn from scratch** by
`backend/scripts/make_sample_documents.py`. The cards say so on their face.

- They are **not** real identity documents.
- They describe **no real person** and contain **no real personal data**
  (`SAMPLE PERSON`, `DEMO-0001`, `1 EXAMPLE STREET, DEMO CITY`).
- They carry **no ground-truth label**. `samples.json` and the API both return
  `labels: none`. A "clean" card means *no deliberate edit was applied*, not
  *genuine*.
- No FantasyID (or any other real-document) image is redistributed here. The
  benchmark images live outside this repository; see
  `documentation/DATASET_AND_MODEL.md` for attribution and licence notes.

## Collection

| File | Category | What it exercises |
|---|---|---|
| `synthetic_id_clean.jpg` | clean | Baseline pipeline: readable text, no deliberate edit |
| `synthetic_id_phone.jpg` | challenging | Smaller, noisy, tinted, JPEG q64 — everyday phone capture |
| `synthetic_id_edited.jpg` | manipulated | Name and date of birth re-lettered on a re-compressed patch |
| `synthetic_id_lowlight.jpg` | challenging | −6° rotation, 55% darker, blurred, noisy — breaks OCR |
| `synthetic_id_compressed.jpg` | challenging | Downscaled to 43% and re-encoded at q22 — heavy blockiness |

`samples.json` is the manifest served by `GET /api/v1/samples`; only files
listed there can be downloaded from the API.

## Regenerating

```cmd
python backend\scripts\make_sample_documents.py            :: keeps existing files
python backend\scripts\make_sample_documents.py --overwrite
```

Requires Pillow only. Fonts: DejaVu is used where available, Arial on Windows,
otherwise Pillow's built-in font (slightly smaller text).

## Using them

- In the UI: **Document Screening → Sample documents → Use this sample**.
- Over HTTP: `GET /api/v1/samples`, then
  `GET /api/v1/samples/synthetic_id_edited.jpg`.
- These files are also handy for trying the API by hand:

```cmd
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/screenings -H "Authorization: Bearer %TOKEN%" -F "file=@sample_documents\synthetic_id_edited.jpg;type=image/jpeg" -F "document_type=Identity Document"
```
