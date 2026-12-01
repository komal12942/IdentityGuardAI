"""Module 4: experimental attack indicator (ONNX MobileNetV2 baseline).

What this module is
-------------------
It runs the already-trained frozen MobileNetV2 baseline
(``baseline_mobilenetv2_224``) through ONNX Runtime and reports the model's
sigmoid score for one uploaded document image, next to the validation
threshold that was selected during training.

What this module is NOT
-----------------------
It is not an authenticity classifier and it never returns a
``genuine`` / ``forged`` verdict. The model was trained on the *face-text*
manipulation family only, on a single internal split, and at the saved
threshold (0.7649) it reaches 28.1% sensitivity at 95.8% specificity. It
therefore misses most manipulations: a score below the threshold is **not**
evidence that a document is authentic or unaltered, and a score at or above it
is a review prompt, never a finding. The official and custom test sets were
never loaded or evaluated.

Preprocessing
-------------
``preprocess_for_model()`` re-implements the frozen ``letterbox-v1`` contract
(``ml_outputs/checkpoints/baseline_mobilenetv2_224/preprocess.json``) in
Pillow + NumPy so the backend does not need PyTorch:

    RGB -> proportional bicubic resize (antialias, reducing_gap=3.0)
    -> centered constant black padding -> NCHW float32 / 255
    -> ImageNet mean/std normalization

``ml/scripts/export_onnx.py`` verifies this implementation against
``identityguard_ml.training.preprocess_image`` and against the ONNX graph, so
the two paths cannot drift silently. EXIF orientation is deliberately *not*
applied, because training loaded images exactly as stored.

Error contract
--------------
Inference problems never raise into the screening pipeline:

* ``status="unavailable"`` - ONNX Runtime is not installed or the exported
  model/metadata is missing or unloadable.
* ``status="error"`` - the supplied bytes could not be decoded or inference
  failed unexpectedly.
* ``status="ok"`` - a score was produced.

The screening workflow records the status and continues either way; the attack
indicator never changes ``Screening.status``, ``Screening.result``,
``Screening.risk_score`` or the tampering assessment.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

ATTACK_INDICATOR_NOTICE = (
    "Experimental screening aid only. The trained model produces an attack "
    "indicator for the face-text manipulation family it was trained on; a "
    "score at or above the validation threshold is a prompt for human review, "
    "not proof that a document was altered. Validation sensitivity was only "
    "28.1% at 95.8% specificity, so most manipulations are missed: a score "
    "below the threshold does not show that a document is authentic or safe."
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = (
    REPO_ROOT
    / "ml_outputs"
    / "checkpoints"
    / "baseline_mobilenetv2_224"
    / "model.onnx"
)
DEFAULT_THRESHOLD = 0.7648935317993164

INPUT_SIZE = (224, 224)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PADDING_COLOR = (0, 0, 0)
PREPROCESSING_VERSION = "letterbox-v1"

__all__ = [
    "ATTACK_INDICATOR_NOTICE",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_THRESHOLD",
    "PREPROCESSING_VERSION",
    "AttackIndicatorError",
    "AttackIndicatorUnavailable",
    "ErrorInfo",
    "AttackIndicatorResult",
    "preprocess_for_model",
    "analyze_attack_indicator",
]


class AttackIndicatorError(Exception):
    """Base class for problems raised while loading the model or imaging."""

    code = "attack_indicator_error"


class AttackIndicatorUnavailable(AttackIndicatorError):
    """The model or ONNX Runtime cannot be used in this environment."""

    code = "model_unavailable"


@dataclass
class ErrorInfo:
    """Structured error (mirrors the OCR and tampering modules)."""

    code: str
    message: str


@dataclass
class AttackIndicatorResult:
    """Envelope with ``status`` of ``"ok"``, ``"unavailable"`` or ``"error"``."""

    status: str
    score: Optional[float] = None
    threshold: Optional[float] = None
    above_threshold: Optional[bool] = None
    indicators: Dict[str, Any] = field(default_factory=dict)
    model: Optional[Dict[str, Any]] = None
    error: Optional[ErrorInfo] = None
    notice: str = ATTACK_INDICATOR_NOTICE
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.score is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "score": self.score,
            "threshold": self.threshold,
            "above_threshold": self.above_threshold,
            "indicators": dict(self.indicators),
            "model": dict(self.model) if self.model is not None else None,
            "error": asdict(self.error) if self.error is not None else None,
            "notice": self.notice,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


# ---------------------------------------------------------------------------
# Model loading (cached per path)
# ---------------------------------------------------------------------------
_MODEL_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def resolve_model_path(model_path: Optional[str] = None) -> Path:
    """Resolve the model path from an argument, ``ML_MODEL_PATH``, or the default."""
    raw = (model_path or os.environ.get("ML_MODEL_PATH") or "").strip()
    if not raw:
        return DEFAULT_MODEL_PATH
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _metadata_path(model_file: Path) -> Path:
    return model_file.with_suffix(model_file.suffix + ".meta.json")


def _read_metadata(model_file: Path) -> Dict[str, Any]:
    meta_file = _metadata_path(model_file)
    if not meta_file.is_file():
        logger.warning("Attack-indicator metadata is missing: %s", meta_file)
        return {}
    try:
        with meta_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:  # noqa: BLE001 - metadata must never break screening
        logger.warning("Attack-indicator metadata could not be read: %s", meta_file)
        return {}
    return payload if isinstance(payload, dict) else {}


def load_model(
    model_path: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Return a cached ``(InferenceSession, metadata)`` pair or raise.

    Raises :class:`AttackIndicatorUnavailable` when ONNX Runtime is missing or
    the exported model cannot be loaded.
    """
    path = resolve_model_path(model_path)
    key = str(path)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    if not path.is_file():
        raise AttackIndicatorUnavailable(
            f"Attack-indicator model not found at {path}. Export it with "
            "`python ml/scripts/export_onnx.py`, or set ML_MODEL_PATH."
        )

    try:
        import onnxruntime  # imported lazily: the backend runs without it
    except Exception as exc:  # noqa: BLE001 - any import failure means unavailable
        raise AttackIndicatorUnavailable(
            "ONNX Runtime is not installed in the backend environment "
            "(`pip install onnxruntime`)."
        ) from exc

    try:
        session = onnxruntime.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # noqa: BLE001 - corrupt or incompatible model
        raise AttackIndicatorUnavailable(
            f"ONNX Runtime could not load the model "
            f"({type(exc).__name__}: {exc})."
        ) from exc

    metadata = _read_metadata(path)
    _MODEL_CACHE[key] = (session, metadata)
    return session, metadata


# ---------------------------------------------------------------------------
# Preprocessing (frozen letterbox-v1, torch-free)
# ---------------------------------------------------------------------------
def preprocess_for_model(
    image: Image.Image,
    size: Tuple[int, int] = INPUT_SIZE,
    mean: Tuple[float, float, float] = MEAN,
    std: Tuple[float, float, float] = STD,
) -> np.ndarray:
    """Letterbox + ImageNet normalization. Returns a contiguous CHW float32 array.

    This mirrors ``identityguard_ml.training.preprocess_image`` step for step so
    that backend and training-time preprocessing cannot diverge.
    """
    image = image.convert("RGB")
    target_w, target_h = size
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image.size}")

    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, int(round(width * scale))))
    new_h = max(1, min(target_h, int(round(height * scale))))

    resized = image.resize(
        (new_w, new_h),
        resample=Image.Resampling.BICUBIC,
        reducing_gap=3.0,
    )
    canvas = Image.new("RGB", (target_w, target_h), PADDING_COLOR)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.ascontiguousarray(array.transpose(2, 0, 1))
    mean_array = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    return ((chw - mean_array) / std_array).astype(np.float32)


def _load_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes exactly as training loaded images (no EXIF rotation)."""
    if not data:
        raise AttackIndicatorError("Image bytes are empty.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise AttackIndicatorError(
            f"Image could not be decoded ({type(exc).__name__})."
        ) from exc
    return image


def _predict(session: Any, batch: np.ndarray) -> float:
    inputs = session.get_inputs()
    if not inputs:
        raise AttackIndicatorError("The ONNX model declares no inputs.")
    outputs = session.run(None, {inputs[0].name: batch.astype(np.float32)})
    return float(np.asarray(outputs[0]).reshape(-1)[0])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def analyze_attack_indicator(
    data: bytes, model_path: Optional[str] = None
) -> AttackIndicatorResult:
    """Score one document image; never raises for expected failures."""
    started = time.perf_counter()

    def elapsed() -> float:
        return (time.perf_counter() - started) * 1000.0

    try:
        session, metadata = load_model(model_path)
    except AttackIndicatorUnavailable as exc:
        return AttackIndicatorResult(
            status="unavailable",
            error=ErrorInfo(exc.code, str(exc)),
            elapsed_ms=elapsed(),
        )
    except Exception as exc:  # noqa: BLE001 - never break screening
        logger.exception("Unexpected attack-indicator model failure")
        return AttackIndicatorResult(
            status="unavailable",
            error=ErrorInfo("model_unavailable", f"{type(exc).__name__}: {exc}"),
            elapsed_ms=elapsed(),
        )

    try:
        image = _load_image(data)
        batch = preprocess_for_model(image)[None, ...]
        score = _predict(session, batch)
    except Exception as exc:  # noqa: BLE001 - report, never raise
        logger.warning("Attack indicator could not be computed: %s", exc)
        return AttackIndicatorResult(
            status="error",
            error=ErrorInfo("inference_failed", f"{type(exc).__name__}: {exc}"),
            elapsed_ms=elapsed(),
        )

    try:
        threshold = float(metadata.get("threshold", DEFAULT_THRESHOLD))
    except (TypeError, ValueError):
        threshold = DEFAULT_THRESHOLD

    above_threshold = score >= threshold
    evaluation = metadata.get("evaluation") or {}

    return AttackIndicatorResult(
        status="ok",
        score=round(score, 6),
        threshold=round(threshold, 6),
        above_threshold=above_threshold,
        indicators={
            "score": round(score, 6),
            "threshold": round(threshold, 6),
            "threshold_margin": round(score - threshold, 6),
            "above_threshold": above_threshold,
            "validated_sensitivity": evaluation.get("sensitivity"),
            "validated_specificity": evaluation.get("specificity"),
        },
        model={
            "run_id": metadata.get("run_id"),
            "preprocessing_version": metadata.get(
                "preprocessing_version", PREPROCESSING_VERSION
            ),
            "opset": metadata.get("opset"),
            "onnx_sha256": metadata.get("onnx_sha256"),
            "threshold": round(threshold, 6),
        },
        elapsed_ms=elapsed(),
    )
