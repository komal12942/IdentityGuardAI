# Dataset and model methodology

## 1. Dataset: FantasyID

| Property | Value |
|---|---|
| Name | FantasyID (face + text identity document manipulation benchmark) |
| Local archive | `datasets/raw/FantasyID.tgz` (2,554,330,167 bytes) — **not** redistributed |
| Official training set | 1,899 images, 211 identities |
| Official test set | 1,385 rows (labels preserved, images only fingerprinted, never written to disk) |
| Manipulation family | `face_text` (1,266 of 1,899 training images), plus `bonafide` (633) |
| Devices | `huawei`, `iphone15pro`, `scan` (633 each) |
| Face sources | `AMFD_Faces_Final` (981), `facelab_london` (918) |
| Countries | 10 (arabic, chinese, french, indian, persian, portugal, russian, turkiye, ukraine, usa) |
| Damage families | `bonafide`, `digital_1`, `digital_2` |

The archive is not part of this repository or of the transfer ZIP. Only derived
artefacts are kept: `ml_outputs/manifests/*.csv` (paths, labels, identity keys,
hashes), `ml_outputs/splits/*.json` and the trained checkpoint.

Attribution: FantasyID is an academic benchmark; any redistribution or
publication must follow the licence of the original release. This project only
stores manifests and model weights derived from a locally obtained copy. Check
the dataset's own licence before sharing anything beyond those artefacts.

## 2. Protocol (lock these rules)

- **Track 1** uses only the official training set, grouped by `(face_db, face_id)`
  so no identity appears in two splits.

| Split | Groups | Images | Purpose |
|---|---:|---:|---|
| train | 148 | 1,332 | fitting only |
| val | 32 | 288 | early stopping (PR-AUC), threshold (≥95% specificity), model selection |
| test | 31 | 279 | one-shot identity-generalisation report |

- **Track 2** is the untouched official test set (1,385 images), evaluated once
  after the model and threshold were frozen, and reported three ways: all
  images, the 151 test-only identities (752 images), and the 211 overlapping
  identities (633 attack-only images, a sensitivity diagnostic).
- Exact 70/15/15 is impossible with 211 groups of 9 images; 148/32/31 is the
  closest allocation (70.14 / 15.17 / 14.69).
- Neither test set is used for tuning. Re-running the freezer with the same
  manifest and seed reproduces `ml_outputs/splits/track1_grouped_v1.sha256`.
- Integrity gates in `ml/scripts/verify_artifacts.py` fail the pipeline on
  identity overlap, duplicate SHA-256 across splits, filename-stem leakage,
  missing classes/families/devices in a split, or an official-test image
  appearing in training.

## 3. Model

- Architecture: **MobileNetV2**, ImageNet-pretrained backbone, 2-class head
  (`bonafide` vs `attack`).
- Input: 224×224 RGB, **letterbox-v1** preprocessing — preserve aspect ratio,
  pad with the training fill colour, no EXIF orientation rotation (matching how
  training loaded images).
- The checkpoint is frozen; this project did **not** retrain it.

Frozen artefacts in `ml_outputs/checkpoints/baseline_mobilenetv2_224/`:

| File | Contents |
|---|---|
| `model.pt` | `state_dict`, architecture tag, threshold, preprocessing SHA-256 |
| `model.onnx` | opset 17, fixed 224×224 input, dynamic batch, 8,876,644 bytes, sha256 `3e927f37…24d7cb` |
| `model.onnx.meta.json` | threshold, preprocessing version, evaluation metrics, limitations |
| `preprocess.json`, `train_config.json`, `val_metrics.json` | reproducible configuration and metrics |

## 4. Validation metrics at the deployed threshold

Threshold `0.7648935317993164`, chosen during training as the lowest threshold
reaching ≥95% specificity on the validation split:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.738 |
| PR-AUC | 0.857 |
| Precision | 0.931 |
| **Sensitivity (recall)** | **0.28125 (28.1%)** |
| **Specificity** | **0.95833 (95.8%)** |

Interpretation, stated plainly:

- At the deployed operating point the model catches about **28 of every 100**
  manipulations in its own validation split. It is a low-sensitivity screening
  aid, not a detector.
- Specificity 95.8% means about **4 of every 100** unmanipulated images fall
  above the threshold. Those are review prompts, not findings.
- The model was trained on `face_text` manipulations only. Photo swaps,
  document-template edits, print/scan forgeries and generative replacements are
  outside its training distribution and were never evaluated.
- All numbers come from a single internal split; there is no cross-validation,
  no confidence interval and no re-tuning since the freeze.

## 5. ONNX export and parity

`ml/scripts/export_onnx.py` reloads the frozen checkpoint, exports opset 17 and
refuses to write the artefacts unless three gates pass:

1. **Random-input parity** — PyTorch vs ONNX Runtime for batch 1 and batch 3:
   maximum absolute difference `7.153e-07`.
2. **Sample-document parity** — `backend/sample_id.jpg`: PyTorch `0.115344`,
   ONNX Runtime `0.115344` at threshold `0.764894`, `above_threshold = False`.
3. **Preprocessing parity** — the backend's PIL+NumPy letterbox equals
   `identityguard_ml.training.preprocess_image` with maximum absolute
   difference `0.0`.

Re-export (optional, needs torch/torchvision/onnx in `ml_env`):

```powershell
.\ml_env\Scripts\python.exe ml\scripts\export_onnx.py --overwrite
```

The script also re-reads the validation metrics and embeds them in
`model.onnx.meta.json` so the runtime notice can quote them.

## 6. What the backend does with the model

`backend/app/ai_modules/attack_indicator.py`:

- Lazy-imports `onnxruntime`; if either the package or the file is missing the
  status is `unavailable` and screening continues.
- Re-implements letterbox-v1 in PIL + NumPy (no torch in the backend
  environment), verified equal to the training implementation.
- Scores the **original uploaded bytes**, so the tensor is identical to the one
  used during export verification.
- Returns `score`, `threshold`, `above_threshold`, the validated metrics, the
  model fingerprint (sha256, opset, run id) and the limitation notice.
- Never writes `Screening.result`, `Screening.risk_score`, the tampering
  assessment or the Completed/Failed decision.
