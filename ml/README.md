# IdentityGuard ML pipeline

Stage 1 only: dataset extraction, manifest generation, and the frozen
identity-grouped split. **No model training and no backend/frontend changes
live here.**

The pipeline uses only the Python standard library plus Pillow, both already
present in `ml_env`. Do not install PyTorch into `backend/venv`.

## Layout

```
ml/
  identityguard_ml/   # importable package
  scripts/            # CLI entry points
  tests/              # stdlib unittest suite (synthetic fixtures only)
```

Generated artifacts are written under `ml_outputs/` (gitignored):

| Artifact | Purpose |
|---|---|
| `manifests/fantasyid_train_manifest.csv` | 1,899 official-train images with labels, identity, fingerprints |
| `manifests/fantasyid_train_manifest.meta.json` | Counts, SHA-256, extraction metadata |
| `manifests/fantasyid_official_test_manifest.csv` | 1,385 official-test rows (labels preserved, no images extracted) |
| `manifests/fantasyid_official_test_manifest.meta.json` | Counts and identity-overlap summary |
| `splits/track1_grouped_v1.json` | Frozen group-to-split assignment and statistics |
| `splits/track1_grouped_v1.sha256` | Assignment checksum |
| `reports/stage1_validation.json` | Full check report and near-duplicate diagnostics |

The official training images are extracted to `datasets/FantasyID/`
(gitignored). Official test images are streamed from the archive for
fingerprinting and are never written to disk.

## Protocol

Track 1 uses only the official training set, grouped by `(face_db, face_id)`:

| Split | Groups | Images | Use |
|---|---:|---:|---|
| train | 148 | 1,332 | fitting only |
| val | 32 | 288 | early stopping (PR-AUC), threshold (>=95% specificity), model selection |
| test | 31 | 279 | one-shot identity-generalisation report |

Exact 70/15/15 is impossible with 211 groups of 9 images; 148/32/31 is the
closest allocation (70.14 / 15.17 / 14.69). Validation is slightly larger than
the custom test because it drives all selection decisions.

Track 2 is the untouched official test set (1,385 images), evaluated once after
the model and threshold are frozen. It is reported three ways: all images,
the 151 test-only identities (752 images), and the 211 overlapping identities
(633 attack-only images, sensitivity diagnostic).

Neither test set is used for tuning. Re-running `freeze_split.py` with the same
manifest and seed reproduces the same hash; a different assignment requires an
explicit `--force` and should be treated as a new protocol version.

## Commands

Run from the repository root:

```powershell
$env:PYTHONPATH = "ml"

# Unit tests
.\ml_env\Scripts\python.exe -m unittest discover -s ml\tests -t ml -v

# 1. Extract official train tree and build both manifests
.\ml_env\Scripts\python.exe ml\scripts\build_manifest.py

# 2. Freeze the seed-0 split
.\ml_env\Scripts\python.exe ml\scripts\freeze_split.py --seed 0

# 3. Run all integrity/leakage/balance checks
.\ml_env\Scripts\python.exe ml\scripts\verify_artifacts.py
```

`build_manifest.py --skip-extract` reuses an existing extracted tree;
`--no-test-fingerprints` skips SHA-256/dHash for official-test images.

## Automated checks

Hard failures stop the pipeline:

- manifest row/group counts, unique image paths, nine images per identity;
- zero identity-group overlap across train/val/test;
- every split contains both classes, both attack families, all three devices
  and both face DBs;
- exact SHA-256 duplicates never cross splits;
- filename stems (a second identity proxy: all nine images of an identity share
  one stem) never map to more than one identity or more than one split;
- no official-test image path or byte-identical image appears in training;
- official-test row/identity/overlap counts and preserved labels/metadata;
- split hash reproduces on regeneration and matches its sidecar.

Report-only:

- dHash near-duplicate pairs across splits (Hamming <= 6), broken down into
  same-country, cross-country and same-stem pairs;
- per-split country coverage (balance objective, not a hard protocol rule).

Whole-document dHash is dominated by the shared ID-card template: on the real
data, all reported cross-split pairs are same-country and all have different
stems. Cross-country and same-stem counts are therefore the meaningful leak
signals, and both are zero. Template similarity remains a confounder to measure
during training (per-country metrics and a metadata-only baseline).

## Not in scope yet

Model training, calibration, ONNX export, backend/frontend integration, and
database changes. Those wait for later approval gates.
