"""Module 3: Document tampering analysis.

This module provides *triage* signals for uploaded identity-document images.
It implements three complementary techniques, each of which is deliberately
conservative and explainable:

Error Level Analysis (ELA)
    The image is re-compressed as JPEG at a configurable quality and compared
    with the decoded original.  Regions with a different JPEG compression
    history often show a different error level.  ELA is only meaningful when
    the input really has a JPEG history; PNG, BMP, WebP, screenshots, resized
    arrays and in-memory images are reported as *not applicable* instead of
    producing a misleading heatmap.

Local anomaly analysis
    A non-linear (median) residual removes thin structures such as text
    strokes and hairlines.  Sliding windows then measure the *occupancy* of
    strong residual pixels (the fraction of pixels whose high-frequency
    residual exceeds a threshold) and compare each window with the document
    baseline using robust median/MAD statistics.  Occupancy is used instead of
    mean energy so that a single text line cannot dominate a window.

Image consistency analysis
    Global, measurable indicators: noise level, noise heterogeneity, JPEG
    blockiness, edge density, saturation ratio, dynamic range, contrast, mean
    intensity, distinct grey levels and inter-channel correlation.

The module NEVER returns a binary ``genuine`` / ``forged`` verdict.  Results
are numeric indicators, coordinates of regions that *may* merit review, and a
cautious assessment (``no_significant_anomalies`` / ``potential_anomalies`` /
``analysis_inconclusive``).  A human must review every flagged region.

Layers
------
- ``DocumentTamperingAnalyzer``: validates input, runs the techniques and
  returns a ``TamperingResult`` (raises on bad input, like preprocessing).
- ``TamperingPipeline``: wraps the analyzer in OCR-style structured error
  handling and returns a ``TamperingAnalysisResult`` with
  ``status="ok"`` / ``status="error"`` plus an ``ErrorInfo``.
- ``analyze_tampering()``: convenience entry point for API routes.

Error contract
--------------
``TamperingError`` and subclasses (each with a ``code`` attribute) describe
expected problems with the supplied image: empty, not an image, corrupt or
truncated, unsupported format, too small, too many pixels, wrong Python type.
``TamperingConfigError`` (a ``ValueError``) is raised for invalid
configuration; configuration problems are programming errors and are never
converted into a result object.

Dependencies
------------
Pillow (decoding, format detection, JPEG round-trip), NumPy (arrays), OpenCV
(filtering, connected components).  No new dependencies beyond the ones the
project already uses, no trained models, no network access.

What this module does NOT do
----------------------------
It does not use a reference document, EXIF metadata, OCR cross-checks, font
analysis, copy-move detection or any trained classifier.  It does not decide
whether a document is authentic, and it does not detect every kind of edit.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
import os
import time
import warnings as py_warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

TAMPERING_NOTICE = (
    "Screening aid only. Error-level, noise and compression indicators can "
    "highlight regions that merit review, but they do not prove that a "
    "document was altered, and their absence does not prove that it is "
    "authentic. Every flagged region needs review by a qualified human."
)

__all__ = [
    "TAMPERING_NOTICE",
    "AnalysisStatus",
    "TamperingConfig",
    "ImageInfo",
    "ELAResult",
    "AnomalyRegion",
    "LocalAnomalyResult",
    "ConsistencyResult",
    "TamperingResult",
    "ErrorInfo",
    "TamperingAnalysisResult",
    "TamperingError",
    "TamperingInputError",
    "TamperingDecodeError",
    "TamperingFormatError",
    "TamperingSizeError",
    "TamperingConfigError",
    "prepare_document",
    "analyze_ela",
    "analyze_local_anomalies",
    "analyze_consistency",
    "DocumentTamperingAnalyzer",
    "TamperingPipeline",
    "analyze_tampering",
]

# Image modes that carry per-pixel alpha or a palette transparency entry.
_TRANSPARENCY_MODES = ("RGBA", "LA", "PA", "RGBa", "La")

# Images whose pixels carry, or carried, a JPEG compression history.
_JPEG_FORMATS = frozenset({"JPEG"})

# Attribute / mapping keys searched for an image inside a preprocessing-like
# object.  ``color_bgr`` is the actual field of the project's
# PreprocessingResult; the remaining names are common aliases.
_PREPROCESSING_IMAGE_KEYS = (
    "color_bgr",
    "color",
    "bgr",
    "image",
    "processed_image",
    "preprocessed_image",
    "array",
    "data",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class TamperingError(Exception):
    """Base class for expected failures raised by this module."""

    code = "tampering_error"


class TamperingInputError(TamperingError):
    """The supplied image source is missing, malformed or of a wrong type."""

    code = "invalid_input"


class TamperingDecodeError(TamperingInputError):
    """The data is empty, not an image, corrupt or truncated."""

    code = "corrupt_image"


class TamperingFormatError(TamperingDecodeError):
    """The image decoded, but its format is not supported."""

    code = "unsupported_format"


class TamperingSizeError(TamperingInputError):
    """The image is too small, too large, or has too many pixels."""

    code = "invalid_dimensions"


class TamperingConfigError(TamperingError, ValueError):
    """The supplied configuration contains invalid or inconsistent values."""

    code = "invalid_config"


# ---------------------------------------------------------------------------
# Status enum
# ---------------------------------------------------------------------------
class AnalysisStatus(str, Enum):
    """Cautious overall assessment.  Never an authenticity verdict."""

    NO_SIGNIFICANT_ANOMALIES = "no_significant_anomalies"
    POTENTIAL_ANOMALIES = "potential_anomalies"
    ANALYSIS_INCONCLUSIVE = "analysis_inconclusive"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TamperingConfig:
    """All tunable parameters and limits in one validated place.

    ELA
    ---
    ela_quality             JPEG quality used for re-compression (1-100).
    ela_amplification       Multiplier applied to the residual for the heatmap.
    ela_block_size          Tile size (pixels) for block-level ELA scores.
    ela_hotspot_sigma       Hotspot threshold = mean + sigma * std.
    ela_activity_threshold  High-activity pixel ratio that counts as a signal.

    Local anomaly analysis
    ----------------------
    noise_pixel_threshold   Residual magnitude (0-255) considered "noisy".
    anomaly_median_kernel   Odd median-filter size used to build the residual.
    anomaly_window          Odd window size (pixels) of the sliding analysis.
    anomaly_stride          Step between analysed windows, in pixels.
    anomaly_z_threshold     Robust z-score needed for a window to be flagged.
    anomaly_min_scale       Floor for the MAD-based scale (occupancy units) so a
                            perfectly flat document cannot produce infinities.
    anomaly_abs_floor       Minimum window occupancy (0-1) for the high side.
    anomaly_relative_ratio  Minimum occupancy relative to the document median.
    anomaly_min_region_pixels  Regions smaller than this are discarded.
    anomaly_max_regions     Maximum number of regions returned.
    anomaly_strata          Number of local edge-density strata used to build
                            the baseline (1 disables stratification).
    anomaly_min_stratum_windows  Minimum windows in a stratum before its own
                            median/MAD baseline is used.

    Input limits (aligned with preprocessing.py / ocr.py)
    ----------------------------------------------------
    min_image_side      Minimum width and height in pixels (16, as in ocr.py).
    max_image_pixels    Maximum width * height (50,000,000).
    max_input_bytes     Maximum encoded input size (10 MB).
    allowed_formats     Pillow format names accepted (same set as preprocessing).

    Toggles / conventions
    ---------------------
    array_color_order   "bgr" (OpenCV convention, used by the project) or "rgb".
    """

    # --- Error Level Analysis ---------------------------------------------
    ela_quality: int = 90
    ela_amplification: float = 15.0
    ela_block_size: int = 16
    ela_hotspot_sigma: float = 3.0
    ela_activity_threshold: float = 0.01

    # --- Local anomaly analysis -------------------------------------------
    noise_pixel_threshold: float = 6.0
    anomaly_median_kernel: int = 5
    anomaly_window: int = 32
    anomaly_stride: int = 16
    anomaly_z_threshold: float = 3.5
    anomaly_min_scale: float = 0.01
    anomaly_abs_floor: float = 0.25
    anomaly_relative_ratio: float = 1.5
    anomaly_min_region_pixels: int = 256
    anomaly_max_regions: int = 12
    anomaly_strata: int = 8
    anomaly_min_stratum_windows: int = 24

    # --- Input limits ------------------------------------------------------
    min_image_side: int = 16
    max_image_pixels: int = 50_000_000
    max_input_bytes: int = 10 * 1024 * 1024
    allowed_formats: FrozenSet[str] = frozenset({"JPEG", "PNG", "WEBP", "BMP"})

    # --- Toggles -----------------------------------------------------------
    use_ela: bool = True
    use_local_anomalies: bool = True
    use_consistency: bool = True

    array_color_order: str = "bgr"

    def __post_init__(self) -> None:
        if isinstance(self.allowed_formats, str):
            raise TamperingConfigError(
                "allowed_formats must be a collection of format names, "
                "not a single string."
            )
        object.__setattr__(
            self,
            "allowed_formats",
            frozenset(str(item).upper() for item in self.allowed_formats),
        )
        if not self.allowed_formats:
            raise TamperingConfigError("allowed_formats must not be empty.")

        if not isinstance(self.ela_quality, int) or isinstance(
            self.ela_quality, bool
        ):
            raise TamperingConfigError("ela_quality must be an integer.")
        if not 1 <= self.ela_quality <= 100:
            raise TamperingConfigError("ela_quality must be between 1 and 100.")

        positive_floats = {
            "ela_amplification": self.ela_amplification,
            "ela_hotspot_sigma": self.ela_hotspot_sigma,
            "ela_activity_threshold": self.ela_activity_threshold,
            "noise_pixel_threshold": self.noise_pixel_threshold,
            "anomaly_z_threshold": self.anomaly_z_threshold,
            "anomaly_min_scale": self.anomaly_min_scale,
            "anomaly_abs_floor": self.anomaly_abs_floor,
            "anomaly_relative_ratio": self.anomaly_relative_ratio,
        }
        for name, value in positive_floats.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TamperingConfigError(f"{name} must be a number.")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise TamperingConfigError(
                    f"{name} must be a finite positive number."
                )

        if self.ela_activity_threshold > 1:
            raise TamperingConfigError(
                "ela_activity_threshold is a pixel ratio and must be <= 1."
            )
        if self.anomaly_abs_floor > 1:
            raise TamperingConfigError(
                "anomaly_abs_floor is an occupancy ratio and must be <= 1."
            )

        positive_integers = {
            "ela_block_size": (self.ela_block_size, 4),
            "anomaly_window": (self.anomaly_window, 8),
            "anomaly_stride": (self.anomaly_stride, 1),
            "anomaly_min_region_pixels": (self.anomaly_min_region_pixels, 1),
            "anomaly_max_regions": (self.anomaly_max_regions, 1),
            "anomaly_strata": (self.anomaly_strata, 1),
            "anomaly_min_stratum_windows": (self.anomaly_min_stratum_windows, 4),
            "min_image_side": (self.min_image_side, 4),
            "max_image_pixels": (self.max_image_pixels, 1),
            "max_input_bytes": (self.max_input_bytes, 1),
        }
        for name, (value, minimum) in positive_integers.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TamperingConfigError(f"{name} must be an integer.")
            if value < minimum:
                raise TamperingConfigError(f"{name} must be >= {minimum}.")

        if self.anomaly_median_kernel < 3 or self.anomaly_median_kernel % 2 == 0:
            raise TamperingConfigError(
                "anomaly_median_kernel must be an odd integer >= 3."
            )
        if self.anomaly_stride > self.anomaly_window:
            raise TamperingConfigError(
                "anomaly_stride must not exceed anomaly_window."
            )
        if self.array_color_order not in ("bgr", "rgb"):
            raise TamperingConfigError(
                "array_color_order must be 'bgr' or 'rgb'."
            )

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serialisable copy of the configuration."""
        payload: Dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, frozenset):
                payload[item.name] = sorted(value)
            else:
                payload[item.name] = value
        return payload


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass
class ImageInfo:
    """Description of the analysed image (always after EXIF orientation)."""

    width: int
    height: int
    channels: int
    mode: str
    source_format: Optional[str]
    source_kind: str
    is_jpeg: bool
    input_bytes: Optional[int] = None
    source_scale_factor: Optional[float] = None


@dataclass(eq=False)
class ELAResult:
    """Error Level Analysis output.

    ``heatmap`` is a uint8 array of the same height/width as the analysed
    image (residual multiplied by ``ela_amplification`` and clipped to
    0-255).  Statistics are computed on the *unscaled* residual in 0-255
    intensity levels.
    """

    applicable: bool
    quality: Optional[int] = None
    heatmap: Optional[np.ndarray] = field(default=None, repr=False)
    mean: Optional[float] = None
    std: Optional[float] = None
    maximum: Optional[float] = None
    p95: Optional[float] = None
    p99: Optional[float] = None
    hotspot_threshold: Optional[float] = None
    high_activity_ratio: Optional[float] = None
    block_scores: Optional[np.ndarray] = field(default=None, repr=False)
    max_block_score: Optional[float] = None
    mean_block_score: Optional[float] = None
    reason: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self, *, include_heatmap: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "applicable": self.applicable,
            "quality": self.quality,
            "reason": self.reason,
            "mean": _round(self.mean),
            "std": _round(self.std),
            "maximum": _round(self.maximum),
            "p95": _round(self.p95),
            "p99": _round(self.p99),
            "hotspot_threshold": _round(self.hotspot_threshold),
            "high_activity_ratio": _round(self.high_activity_ratio),
            "max_block_score": _round(self.max_block_score),
            "mean_block_score": _round(self.mean_block_score),
            "heatmap_shape": (
                list(self.heatmap.shape) if self.heatmap is not None else None
            ),
            "block_grid_shape": (
                list(self.block_scores.shape)
                if self.block_scores is not None
                else None
            ),
            "notes": list(self.notes),
        }
        if include_heatmap and self.heatmap is not None:
            payload["heatmap"] = self.heatmap.tolist()
        else:
            payload["heatmap"] = None
        return payload


@dataclass(eq=False)
class AnomalyRegion:
    """A rectangular region whose local noise occupancy is an outlier.

    Coordinates are pixels, relative to the analysed image, with
    ``x + width <= image_width`` and ``y + height <= image_height``.
    The label deliberately says *potential*; a region is a review hint, not
    evidence of editing.
    """

    x: int
    y: int
    width: int
    height: int
    score: float
    direction: str
    occupancy: float
    baseline_occupancy: float
    mean_residual: float
    mean_intensity: float
    edge_density: float
    label: str = "potential_local_anomaly"

    @property
    def area(self) -> int:
        return int(self.width) * int(self.height)

    @property
    def bounds(self) -> Tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)`` in pixels, upper bound exclusive."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
            "score": _round(self.score),
            "direction": self.direction,
            "occupancy": _round(self.occupancy),
            "baseline_occupancy": _round(self.baseline_occupancy),
            "mean_residual": _round(self.mean_residual),
            "mean_intensity": _round(self.mean_intensity),
            "edge_density": _round(self.edge_density),
            "label": self.label,
        }


@dataclass(eq=False)
class LocalAnomalyResult:
    """Output of the sliding-window local anomaly analysis."""

    analyzed: bool
    regions: List[AnomalyRegion] = field(default_factory=list)
    window: Optional[int] = None
    stride: Optional[int] = None
    z_threshold: Optional[float] = None
    num_windows: int = 0
    max_score: float = 0.0
    median_occupancy: Optional[float] = None
    robust_scale: Optional[float] = None
    strata: int = 1
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analyzed": self.analyzed,
            "window": self.window,
            "stride": self.stride,
            "z_threshold": _round(self.z_threshold),
            "num_windows": int(self.num_windows),
            "max_score": _round(self.max_score),
            "median_occupancy": _round(self.median_occupancy),
            "robust_scale": _round(self.robust_scale),
            "strata": int(self.strata),
            "regions": [region.to_dict() for region in self.regions],
            "notes": list(self.notes),
        }


@dataclass(eq=False)
class ConsistencyResult:
    """Global, descriptive indicators.  They cannot localise an edit."""

    indicators: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "indicators": {
                key: _round(value) for key, value in self.indicators.items()
            },
            "notes": list(self.notes),
        }


@dataclass(eq=False)
class TamperingResult:
    """Complete analysis output.  Contains no authenticity verdict."""

    assessment: AnalysisStatus
    image_info: ImageInfo
    ela: ELAResult
    local_anomalies: LocalAnomalyResult
    consistency: ConsistencyResult
    indicators: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    config: Optional[TamperingConfig] = None

    @property
    def status(self) -> AnalysisStatus:
        """Alias of :attr:`assessment` for callers that prefer ``status``."""
        return self.assessment

    @property
    def ela_heatmap(self) -> Optional[np.ndarray]:
        """The ELA heatmap, or ``None`` when ELA did not apply."""
        return self.ela.heatmap

    @property
    def suspicious_regions(self) -> List[AnomalyRegion]:
        """Regions that may merit human review (never confirmed edits)."""
        return list(self.local_anomalies.regions)

    def to_dict(self, *, include_heatmap: bool = False) -> Dict[str, Any]:
        """JSON-serialisable payload; the heatmap is opt-in (it is large)."""
        return {
            "assessment": self.assessment.value,
            "image": asdict(self.image_info),
            "ela": self.ela.to_dict(include_heatmap=include_heatmap),
            "local_anomalies": self.local_anomalies.to_dict(),
            "consistency": self.consistency.to_dict(),
            "indicators": {
                key: _round(value) for key, value in self.indicators.items()
            },
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "config": self.config.to_dict() if self.config is not None else None,
        }


@dataclass
class ErrorInfo:
    """Structured error for expected failures (mirrors ocr.py's ErrorInfo)."""

    code: str
    message: str


@dataclass
class TamperingAnalysisResult:
    """Envelope with ``status`` of ``"ok"`` or ``"error"``.

    This mirrors ``IdentityOCRResult`` from ``ocr.py``: expected processing
    failures are reported here instead of being raised, while configuration
    errors and programming errors still raise.
    """

    status: str
    result: Optional[TamperingResult] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[ErrorInfo] = None
    notice: str = TAMPERING_NOTICE

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.result is not None

    @property
    def assessment(self) -> Optional[str]:
        """The cautious assessment string, or ``None`` on error."""
        return self.result.assessment.value if self.result is not None else None

    def to_dict(self, *, include_heatmap: bool = False) -> Dict[str, Any]:
        return {
            "status": self.status,
            "result": (
                self.result.to_dict(include_heatmap=include_heatmap)
                if self.result is not None
                else None
            ),
            "warnings": list(self.warnings),
            "error": asdict(self.error) if self.error is not None else None,
            "notice": self.notice,
        }


@dataclass(eq=False)
class LoadedDocument:
    """A validated image in RGB uint8 plus metadata used by the techniques."""

    image: np.ndarray = field(repr=False)
    info: ImageInfo
    upstream_warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _get_value(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


@contextlib.contextmanager
def _bomb_warnings_as_errors() -> Iterator[None]:
    """Raise Pillow's decompression-bomb warning as an error (as Module 1)."""
    with py_warnings.catch_warnings():
        py_warnings.simplefilter("error", Image.DecompressionBombWarning)
        yield


def _translate_decode_error(exc: BaseException, stage: str) -> TamperingError:
    """Map any Pillow failure onto this module's exception hierarchy."""
    if isinstance(
        exc, (Image.DecompressionBombError, Image.DecompressionBombWarning)
    ):
        return TamperingSizeError(
            "Image exceeds Pillow's decompression-bomb pixel limit."
        )
    if isinstance(exc, UnidentifiedImageError):
        return TamperingDecodeError("Data is not a recognisable image.")
    return TamperingDecodeError(
        f"Image could not be {stage} ({type(exc).__name__}: {exc})."
    )


def _upstream_warnings(value: Any) -> List[str]:
    """Prefix preprocessing warnings so their origin stays visible."""
    if value is None:
        return []
    if isinstance(value, str):
        return [f"preprocessing: {value}"]
    try:
        return [f"preprocessing: {item}" for item in value]
    except TypeError:
        return []


def _to_uint8(array: np.ndarray) -> np.ndarray:
    """Convert a numeric array to uint8 without inventing detail."""
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if not np.issubdtype(array.dtype, np.number):
        raise TamperingInputError(f"Unsupported image array dtype: {array.dtype}")
    if array.dtype == np.uint8:
        return array

    values = np.nan_to_num(array.astype(np.float64))
    if values.size and float(values.max()) <= 1.0 and float(values.min()) >= 0.0:
        values = values * 255.0
    return np.clip(values, 0.0, 255.0).astype(np.uint8)


def _array_to_rgb(array: np.ndarray, config: TamperingConfig) -> np.ndarray:
    """Normalise any supported NumPy image to contiguous RGB uint8."""
    if array.size == 0:
        raise TamperingDecodeError("Image array is empty.")
    if array.ndim not in (2, 3):
        raise TamperingInputError(
            "Image array must have two or three dimensions."
        )
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise TamperingInputError(
            "Image array must have 1, 3 or 4 channels."
        )

    data = _to_uint8(array)
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]

    if data.ndim == 2:
        data = np.repeat(data[:, :, None], 3, axis=2)
    elif data.shape[2] == 4:
        order = [2, 1, 0, 3] if config.array_color_order == "bgr" else [0, 1, 2, 3]
        rgba = data[:, :, order].astype(np.float32)
        alpha = rgba[:, :, 3:4] / 255.0
        data = np.clip(
            rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha), 0.0, 255.0
        ).astype(np.uint8)
    elif config.array_color_order == "bgr":
        data = data[:, :, ::-1]

    return np.ascontiguousarray(data, dtype=np.uint8)


def _check_dimensions(width: int, height: int, config: TamperingConfig) -> None:
    if width <= 0 or height <= 0:
        raise TamperingSizeError("Image dimensions must be positive.")
    if min(width, height) < config.min_image_side:
        raise TamperingSizeError(
            f"Image is too small ({width}x{height}); the minimum side is "
            f"{config.min_image_side}px."
        )
    if width * height > config.max_image_pixels:
        raise TamperingSizeError(
            f"Image has {width * height} pixels; the limit is "
            f"{config.max_image_pixels}."
        )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.ascontiguousarray(image, dtype=np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _pil_to_rgb_array(image: Image.Image) -> Tuple[np.ndarray, str]:
    """Convert a Pillow image to RGB uint8, flattening alpha onto white."""
    mode = image.mode
    if mode in _TRANSPARENCY_MODES or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        image = image.convert("RGB")
    return np.array(image, dtype=np.uint8), mode


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
def _format_hint(source: Any) -> Optional[str]:
    for key in ("source_format", "image_format", "format", "file_format"):
        value = _get_value(source, key)
        if isinstance(value, str) and value.strip():
            return value.strip().upper()
    return None


def _scale_hint(source: Any) -> Optional[float]:
    value = _get_value(source, "scale_factor")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _document_from_pil(
    image: Image.Image,
    config: TamperingConfig,
    source_kind: str,
    *,
    format_hint: Optional[str] = None,
    original_mode: Optional[str] = None,
    input_bytes: Optional[int] = None,
) -> LoadedDocument:
    mode = original_mode or image.mode
    fmt = (format_hint or "").upper() or None

    try:
        oriented = ImageOps.exif_transpose(image)
        if oriented is None:
            oriented = image
    except Exception:  # noqa: BLE001 - EXIF problems must never reject pixels
        oriented = image
        logger.debug("EXIF orientation could not be applied", exc_info=True)

    array, _ = _pil_to_rgb_array(oriented)
    height, width = array.shape[:2]
    _check_dimensions(width, height, config)

    info = ImageInfo(
        width=width,
        height=height,
        channels=3,
        mode=mode,
        source_format=fmt,
        source_kind=source_kind,
        is_jpeg=fmt in _JPEG_FORMATS if fmt else False,
        input_bytes=input_bytes,
    )
    return LoadedDocument(image=array, info=info)


def _document_from_bytes(
    data: bytes, config: TamperingConfig, source_kind: str
) -> LoadedDocument:
    if not data:
        raise TamperingDecodeError("Image bytes are empty.")
    if len(data) > config.max_input_bytes:
        raise TamperingSizeError(
            f"Image is {len(data)} bytes; the limit is "
            f"{config.max_input_bytes} bytes."
        )

    try:
        with _bomb_warnings_as_errors():
            image = Image.open(io.BytesIO(data))
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - untrusted input
        raise _translate_decode_error(exc, "opened") from exc

    fmt = (image.format or "").upper()
    if fmt not in config.allowed_formats:
        raise TamperingFormatError(
            f"Format '{fmt or 'unknown'}' is not supported. "
            f"Supported: {sorted(config.allowed_formats)}."
        )

    width, height = image.size
    _check_dimensions(width, height, config)

    try:
        with _bomb_warnings_as_errors():
            image.load()
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - untrusted input
        raise _translate_decode_error(exc, "decoded") from exc

    return _document_from_pil(
        image,
        config,
        source_kind,
        format_hint=fmt,
        original_mode=image.mode,
        input_bytes=len(data),
    )


def _document_from_path(path: Path, config: TamperingConfig) -> LoadedDocument:
    if not path.is_file():
        raise TamperingInputError(f"Image file does not exist: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise TamperingInputError(f"Image file is not readable: {path}") from exc
    if size > config.max_input_bytes:
        raise TamperingSizeError(
            f"Image file is {size} bytes; the limit is "
            f"{config.max_input_bytes} bytes."
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TamperingInputError(f"Image file is not readable: {path}") from exc
    return _document_from_bytes(data, config, "path")


def _document_from_preprocessing(
    source: Any, config: TamperingConfig, depth: int
) -> LoadedDocument:
    if depth >= 2:
        raise TamperingInputError(
            "Could not extract an image from the supplied object "
            "(nesting too deep)."
        )

    candidate: Any = None
    for key in _PREPROCESSING_IMAGE_KEYS:
        value = _get_value(source, key)
        if value is None:
            continue
        if isinstance(
            value,
            (
                np.ndarray,
                Image.Image,
                bytes,
                bytearray,
                memoryview,
                str,
                os.PathLike,
            ),
        ):
            candidate = value
            break

    if candidate is None:
        supported = ", ".join(_PREPROCESSING_IMAGE_KEYS)
        raise TamperingInputError(
            "Unsupported image source. Provide bytes, a path, a Pillow image, "
            "a NumPy array, or an object/dict containing an image under one "
            f"of: {supported}."
        )

    document = _load(candidate, config, depth + 1)

    hint = _format_hint(source)
    if hint and document.info.source_format is None:
        if hint not in config.allowed_formats:
            raise TamperingFormatError(
                f"Format '{hint}' reported by the preprocessing result is not "
                f"supported. Supported: {sorted(config.allowed_formats)}."
            )
        document.info.source_format = hint
        document.info.is_jpeg = hint in _JPEG_FORMATS

    document.info.source_scale_factor = _scale_hint(source)
    document.info.source_kind = "preprocessing"
    document.upstream_warnings = (
        _upstream_warnings(_get_value(source, "warnings"))
        + document.upstream_warnings
    )
    return document


def _load(
    source: Any, config: TamperingConfig, depth: int = 0
) -> LoadedDocument:
    if source is None:
        raise TamperingInputError("No image was provided.")

    if isinstance(source, (bytes, bytearray, memoryview)):
        return _document_from_bytes(bytes(source), config, "bytes")
    if isinstance(source, (str, os.PathLike)):
        return _document_from_path(Path(source), config)
    if isinstance(source, Image.Image):
        return _document_from_pil(
            source,
            config,
            "pillow",
            format_hint=source.format,
        )
    if isinstance(source, np.ndarray):
        array = _array_to_rgb(source, config)
        height, width = array.shape[:2]
        _check_dimensions(width, height, config)
        info = ImageInfo(
            width=width,
            height=height,
            channels=3,
            mode="RGB",
            source_format=None,
            source_kind="numpy",
            is_jpeg=False,
        )
        return LoadedDocument(image=array, info=info)

    return _document_from_preprocessing(source, config, depth)


def prepare_document(
    source: Any, config: Optional[TamperingConfig] = None
) -> Tuple[np.ndarray, ImageInfo, List[str]]:
    """Validate any supported source and return ``(rgb, info, warnings)``.

    ``rgb`` is a contiguous HxWx3 uint8 RGB array; ``warnings`` contains any
    warnings inherited from a preprocessing result.  Raises ``TamperingError``
    subclasses for expected input problems.
    """
    document = _load(source, config or TamperingConfig())
    return document.image, document.info, list(document.upstream_warnings)


# ---------------------------------------------------------------------------
# Technique 1: Error Level Analysis
# ---------------------------------------------------------------------------
def analyze_ela(
    image: np.ndarray,
    config: Optional[TamperingConfig] = None,
    *,
    source_format: Optional[str] = None,
    scale_factor: Optional[float] = None,
) -> ELAResult:
    """Run Error Level Analysis on an RGB uint8 array.

    ELA is only reported for inputs with a real JPEG history: ``source_format``
    must be ``"JPEG"`` and, when ``scale_factor`` is supplied (from a
    preprocessing result), it must be 1.0.  Resizing and other formats yield
    ``applicable=False`` and ``heatmap=None`` with an explanatory ``reason``.
    """
    cfg = config or TamperingConfig()
    if not cfg.use_ela:
        return ELAResult(
            applicable=False,
            reason="ELA is disabled by configuration.",
        )

    fmt = (source_format or "").upper() or None
    if scale_factor is not None and abs(float(scale_factor) - 1.0) > 1e-6:
        return ELAResult(
            applicable=False,
            reason=(
                f"Input was resized before analysis (scale_factor="
                f"{float(scale_factor):.3f}); resampling does not preserve the "
                "JPEG block structure that ELA relies on."
            ),
            notes=["ELA requires the original JPEG pixels at their stored size."],
        )
    if fmt is None:
        return ELAResult(
            applicable=False,
            reason=(
                "Image provenance is unknown (raw array or in-memory image), "
                "so no JPEG compression history can be assumed."
            ),
            notes=["Pass the original uploaded bytes to enable ELA."],
        )
    if fmt not in _JPEG_FORMATS:
        return ELAResult(
            applicable=False,
            reason=(
                f"Source format '{fmt}' has no JPEG compression history; "
                "ELA is only meaningful for JPEG input."
            ),
            notes=[
                "ELA on a non-JPEG image would highlight codec differences, "
                "not editing artefacts."
            ],
        )

    residual, heatmap = _ela_residual(image, cfg.ela_quality, cfg.ela_amplification)
    values = residual.astype(np.float64).ravel()

    mean = float(values.mean())
    std = float(values.std())
    maximum = float(values.max())
    p95 = float(np.percentile(values, 95))
    p99 = float(np.percentile(values, 99))
    hotspot = mean + cfg.ela_hotspot_sigma * std
    high_activity_ratio = float(np.count_nonzero(values > hotspot) / values.size)

    block_scores = _ela_block_scores(residual, cfg.ela_block_size)
    max_block = float(block_scores.max()) if block_scores is not None else None
    mean_block = float(block_scores.mean()) if block_scores is not None else None

    return ELAResult(
        applicable=True,
        quality=int(cfg.ela_quality),
        heatmap=heatmap,
        mean=mean,
        std=std,
        maximum=maximum,
        p95=p95,
        p99=p99,
        hotspot_threshold=hotspot,
        high_activity_ratio=high_activity_ratio,
        block_scores=block_scores,
        max_block_score=max_block,
        mean_block_score=mean_block,
        notes=[
            "ELA residuals depend on the unknown original JPEG quality, so "
            "absolute values are not comparable between images.",
            "Flat, bright areas can show low error levels even after editing, "
            "and text edges always raise the local error level.",
        ],
    )


def _ela_residual(
    image: np.ndarray, quality: int, amplification: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(residual 0-255 float32, uint8 heatmap)`` for an RGB image."""
    if image.dtype != np.uint8 or image.ndim != 3:
        raise TamperingInputError("ELA expects an RGB uint8 array.")
    try:
        buffer = io.BytesIO()
        Image.fromarray(image).save(
            buffer,
            format="JPEG",
            quality=int(quality),
            subsampling=0,
            optimize=False,
            progressive=False,
        )
        buffer.seek(0)
        with Image.open(buffer) as recompressed:
            recompressed.load()
            decoded = np.asarray(recompressed.convert("RGB"), dtype=np.float32)
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - library failure, not user error
        raise TamperingError(
            f"ELA re-compression failed ({type(exc).__name__}: {exc})."
        ) from exc

    original = image.astype(np.float32)
    residual = np.abs(original - decoded).max(axis=2)
    heatmap = np.clip(residual * float(amplification), 0.0, 255.0).astype(
        np.uint8
    )
    return residual, heatmap


def _ela_block_scores(
    residual: np.ndarray, block_size: int
) -> Optional[np.ndarray]:
    height, width = residual.shape
    rows = height // block_size
    cols = width // block_size
    if rows < 1 or cols < 1:
        return None
    trimmed = residual[: rows * block_size, : cols * block_size]
    blocks = trimmed.reshape(rows, block_size, cols, block_size)
    return blocks.mean(axis=(1, 3)).astype(np.float32)


# ---------------------------------------------------------------------------
# Technique 2: local anomaly analysis
# ---------------------------------------------------------------------------
def _stratified_baseline(
    occupancy: np.ndarray,
    edge_density: np.ndarray,
    *,
    global_median: float,
    global_scale: float,
    strata: int,
    min_windows: int,
    min_scale: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Baseline occupancy per window, conditioned on local edge density.

    Printed text, seals, rules and the photo placeholder are legitimately
    busy: those windows have both a high edge density and a high residual
    occupancy.  Comparing them with the blank areas of the same document makes
    every text line an "outlier", which is what produced a full set of regions
    on a clean synthetic card.  Windows are therefore grouped into edge-density
    strata and each window is compared with the median and MAD of its own
    stratum, so like is compared with like.  A pasted, blurred, tone-shifted or
    re-compressed patch remains an outlier among windows of the same structure.
    Strata with too few windows fall back to the document-wide median/scale.
    """
    baseline = np.full(occupancy.shape, float(global_median), dtype=np.float64)
    scale = np.full(occupancy.shape, float(global_scale), dtype=np.float64)
    if strata < 2 or occupancy.size == 0:
        return baseline, scale, 1

    quantiles = np.linspace(0.0, 1.0, int(strata) + 1)[1:-1]
    boundaries = np.unique(np.quantile(edge_density, quantiles))
    if boundaries.size == 0:
        return baseline, scale, 1

    groups = np.searchsorted(boundaries, edge_density, side="right")
    used = 0
    for group in np.unique(groups):
        cells = groups == group
        if int(cells.sum()) < int(min_windows):
            continue
        values = occupancy[cells]
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        baseline[cells] = median
        scale[cells] = max(1.4826 * mad, float(min_scale))
        used += 1

    if used == 0:
        return baseline, scale, 1
    return baseline, scale, used


def analyze_local_anomalies(
    image: np.ndarray,
    config: Optional[TamperingConfig] = None,
) -> LocalAnomalyResult:
    """Find windows whose fine-detail occupancy is a robust outlier.

    A median-filter residual suppresses thin strokes; the window statistic is
    the *fraction* of pixels whose residual exceeds
    ``noise_pixel_threshold``.  Using an occupancy instead of mean energy keeps
    a single text line or table rule from outweighing a genuinely noisy patch.
    Each window is compared with windows of a similar edge density, so ordinary
    printed text is not reported as an anomaly.
    """
    cfg = config or TamperingConfig()
    if not cfg.use_local_anomalies:
        return LocalAnomalyResult(
            analyzed=False,
            notes=["Local anomaly analysis is disabled by configuration."],
        )

    gray = _to_gray(image)
    height, width = gray.shape

    window = min(int(cfg.anomaly_window), height, width)
    if window % 2 == 0:
        window -= 1
    if window < 8:
        return LocalAnomalyResult(
            analyzed=False,
            notes=[
                f"Image is too small ({width}x{height}) for a "
                f"{cfg.anomaly_window}px window analysis."
            ],
        )

    stride = max(1, min(int(cfg.anomaly_stride), window))
    kernel = int(cfg.anomaly_median_kernel)
    if kernel % 2 == 0:
        kernel += 1
    kernel = max(3, min(kernel, window if window % 2 else window - 1))

    background = cv2.medianBlur(gray, kernel)
    residual = np.abs(gray.astype(np.float32) - background.astype(np.float32))

    noisy = (residual > float(cfg.noise_pixel_threshold)).astype(np.float32)
    occupancy_map = cv2.boxFilter(
        noisy,
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    residual_map = cv2.boxFilter(
        residual,
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    intensity_map = cv2.boxFilter(
        gray.astype(np.float32),
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )

    half = window // 2
    ys = np.arange(half, height - half + 1, stride)
    xs = np.arange(half, width - half + 1, stride)
    if ys.size == 0 or xs.size == 0:
        return LocalAnomalyResult(
            analyzed=False,
            notes=["No window position fits inside the image."],
        )

    occupancy = occupancy_map[np.ix_(ys, xs)].astype(np.float64)
    residual_values = residual_map[np.ix_(ys, xs)].astype(np.float64)
    intensity_values = intensity_map[np.ix_(ys, xs)].astype(np.float64)
    num_windows = int(occupancy.size)

    spread = float(occupancy.max() - occupancy.min())
    if spread <= 1e-9:
        return LocalAnomalyResult(
            analyzed=True,
            window=window,
            stride=stride,
            z_threshold=float(cfg.anomaly_z_threshold),
            num_windows=num_windows,
            max_score=0.0,
            median_occupancy=float(np.median(occupancy)),
            robust_scale=None,
            notes=[
                "No local variation was detected; the image is uniform at this "
                "window size, so no outliers can be identified."
            ],
        )

    median_occupancy = float(np.median(occupancy))
    mad = float(np.median(np.abs(occupancy - median_occupancy)))
    robust_scale = max(1.4826 * mad, float(cfg.anomaly_min_scale))

    edge_mask = cv2.Canny(gray, 80, 160)
    # Strata are keyed on the *structure* of the median-filtered background,
    # not on the raw edges of the image: added pixel noise creates edges of its
    # own, and grouping it with real text would hide the very anomaly being
    # looked for.
    # A thin rule is a few pixels wide; dilating its edges keeps it in the
    # "structured" stratum instead of letting it pose as free noise.
    structure_mask = cv2.dilate(
        cv2.Canny(background, 60, 140), np.ones((3, 3), np.uint8)
    )
    structure_density_map = cv2.boxFilter(
        (structure_mask > 0).astype(np.float32),
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    edge_density_values = structure_density_map[np.ix_(ys, xs)].astype(
        np.float64
    )

    baseline, window_scale, strata_used = _stratified_baseline(
        occupancy,
        edge_density_values,
        global_median=median_occupancy,
        global_scale=robust_scale,
        strata=int(cfg.anomaly_strata),
        min_windows=int(cfg.anomaly_min_stratum_windows),
        min_scale=float(cfg.anomaly_min_scale),
    )
    z_scores = (occupancy - baseline) / window_scale
    max_score = float(np.abs(z_scores).max())

    z_threshold = float(cfg.anomaly_z_threshold)
    relative_ratio = float(cfg.anomaly_relative_ratio)
    abs_floor = float(cfg.anomaly_abs_floor)

    high = (z_scores > z_threshold) & (
        occupancy >= np.maximum(abs_floor, baseline * relative_ratio)
    )
    low = (
        (z_scores < -z_threshold)
        & (baseline >= abs_floor)
        & (occupancy <= baseline / relative_ratio)
    )

    flagged = (high | low).astype(np.uint8)
    if not flagged.any():
        return LocalAnomalyResult(
            analyzed=True,
            window=window,
            stride=stride,
            z_threshold=float(cfg.anomaly_z_threshold),
            num_windows=num_windows,
            max_score=max_score,
            median_occupancy=median_occupancy,
            robust_scale=robust_scale,
            strata=strata_used,
            notes=[
                "No window exceeded the configured robust z-score and "
                "occupancy thresholds."
            ],
        )

    count, labels, _, _ = cv2.connectedComponentsWithStats(
        flagged, connectivity=8
    )

    regions: List[AnomalyRegion] = []
    for label in range(1, count):
        cells = labels == label
        rows, cols = np.nonzero(cells)
        if rows.size == 0:
            continue

        x0 = int(xs[int(cols.min())]) - half
        x1 = int(xs[int(cols.max())]) + half + 1
        y0 = int(ys[int(rows.min())]) - half
        y1 = int(ys[int(rows.max())]) + half + 1
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(width, x1)
        y1 = min(height, y1)
        region_width = x1 - x0
        region_height = y1 - y0
        if region_width <= 0 or region_height <= 0:
            continue
        if region_width * region_height < int(cfg.anomaly_min_region_pixels):
            continue

        cell_z = z_scores[cells]
        regions.append(
            AnomalyRegion(
                x=x0,
                y=y0,
                width=region_width,
                height=region_height,
                score=float(np.abs(cell_z).max()),
                direction=(
                    "higher_noise" if float(cell_z.mean()) >= 0.0 else "lower_noise"
                ),
                occupancy=float(occupancy[cells].mean()),
                baseline_occupancy=float(baseline[cells].mean()),
                mean_residual=float(residual_values[cells].mean()),
                mean_intensity=float(intensity_values[cells].mean()),
                edge_density=float((edge_mask[y0:y1, x0:x1] > 0).mean()),
            )
        )

    regions.sort(key=lambda region: region.score, reverse=True)
    regions = regions[: int(cfg.anomaly_max_regions)]

    notes = [
        "Regions are statistical outliers, not confirmed edits; text, stamps, "
        "seals, folds, shadows and scanner artefacts can produce them.",
        "Each window is compared with windows of a similar local edge density, "
        "so ordinary printed text is not treated as an anomaly by itself.",
        "The detector measures fine-detail occupancy, so noise differences "
        "below the configured pixel threshold are not detected.",
    ]
    if not regions:
        notes.append(
            "Outlying windows existed but were all below the minimum region "
            "size or the maximum region count."
        )

    return LocalAnomalyResult(
        analyzed=True,
        regions=regions,
        window=window,
        stride=stride,
        z_threshold=float(cfg.anomaly_z_threshold),
        num_windows=num_windows,
        max_score=max_score,
        median_occupancy=median_occupancy,
        robust_scale=robust_scale,
        strata=strata_used,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Technique 3: image consistency analysis
# ---------------------------------------------------------------------------
def analyze_consistency(
    image: np.ndarray,
    config: Optional[TamperingConfig] = None,
) -> ConsistencyResult:
    """Measure global noise and compression characteristics.

    Every value is measured from the supplied pixels; none of them is a
    verdict, and none of them can localise an edit.
    """
    cfg = config or TamperingConfig()
    if not cfg.use_consistency:
        return ConsistencyResult(
            indicators={},
            notes=["Image consistency analysis is disabled by configuration."],
        )

    gray = _to_gray(image)
    height, width = gray.shape
    gray_float = gray.astype(np.float32)

    indicators: Dict[str, float] = {
        "width": float(width),
        "height": float(height),
        "mean_intensity": float(gray_float.mean()),
        "contrast": float(gray_float.std()),
        "dynamic_range": float(
            np.percentile(gray, 99) - np.percentile(gray, 1)
        ),
        "saturation_ratio": float(
            ((gray <= 2) | (gray >= 253)).mean()
        ),
        "distinct_levels": float(np.count_nonzero(np.bincount(gray.ravel(), minlength=256))),
        "noise_level": _immerkaer_noise(gray_float),
        "blockiness": _blockiness(gray),
        "edge_density": float((cv2.Canny(gray, 80, 160) > 0).mean()),
    }

    indicators["noise_heterogeneity"] = _noise_heterogeneity(
        gray, gray_float
    )

    if image.ndim == 3 and image.shape[2] == 3:
        correlation = _min_channel_correlation(image)
        if correlation is not None:
            indicators["min_channel_correlation"] = correlation

    return ConsistencyResult(
        indicators=indicators,
        notes=[
            "These indicators describe the whole image and cannot localise an "
            "edit; they change with scanning, resizing and re-compression.",
            "Blockiness is expected in any JPEG image and is not, by itself, "
            "suspicious.",
            "High contrast, sharpening and denoising all change the noise "
            "estimate without any editing having taken place.",
        ],
    )


def _immerkaer_noise(gray: np.ndarray) -> float:
    """Robust variant of the Immerkaer (1996) noise estimator."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32
    )
    response = cv2.filter2D(
        gray, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT
    )
    return float(np.median(np.abs(response)) * 1.4826 / 6.0)


def _blockiness(gray: np.ndarray) -> float:
    """Mean gradient on 8-pixel JPEG block boundaries vs. elsewhere."""
    gray_float = gray.astype(np.float32)
    ratios: List[float] = []
    for axis in (0, 1):
        differences = np.abs(np.diff(gray_float, axis=axis))
        if differences.shape[axis] < 8:
            continue
        moved = np.moveaxis(differences, axis, -1)
        index = np.arange(moved.shape[-1])
        on_boundary = (index % 8) == 7
        if not on_boundary.any() or not (~on_boundary).any():
            continue
        boundary_mean = float(moved[..., on_boundary].mean())
        interior_mean = float(moved[..., ~on_boundary].mean())
        ratios.append(boundary_mean / (interior_mean + 1e-6))
    if not ratios:
        return 1.0
    return float(sum(ratios) / len(ratios))


def _noise_heterogeneity(
    gray: np.ndarray, gray_float: np.ndarray
) -> float:
    """Coefficient of variation of the local median-residual map."""
    height, width = gray.shape
    if min(height, width) < 8:
        return 0.0
    window = max(3, min(32, height, width))
    background = cv2.medianBlur(gray, 5 if min(height, width) >= 5 else 3)
    residual = np.abs(gray_float - background.astype(np.float32))
    local = cv2.boxFilter(
        residual,
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    mean = float(local.mean())
    std = float(local.std())
    return std / (mean + 1e-6)


def _min_channel_correlation(image: np.ndarray) -> Optional[float]:
    """Lowest pairwise correlation of the three channels (subsampled)."""
    height, width = image.shape[:2]
    step = max(1, int(math.sqrt((height * width) / 50_000.0)))
    sample = image[::step, ::step].reshape(-1, 3).astype(np.float32)
    if sample.shape[0] < 3:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        # A constant channel makes the correlation undefined; the finite check
        # below drops those values instead of reporting a meaningless number.
        covariance = np.corrcoef(sample, rowvar=False)
    pairs = [covariance[0, 1], covariance[1, 2], covariance[0, 2]]
    finite = [float(value) for value in pairs if np.isfinite(value)]
    if not finite:
        return None
    return min(finite)


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------
_BASE_LIMITATIONS = (
    "Screening indicators only: no result of this module proves that a "
    "document was altered, and no result proves that it is authentic.",
    "ELA depends on the JPEG compression history; PNG, BMP, WebP, screenshots, "
    "resized images and in-memory arrays give unreliable or inapplicable "
    "results, which are reported instead of guessed.",
    "Local anomaly scores are statistical outliers; printed text, stamps, "
    "seals, folds, shadows, reflections, scanner artefacts and table lines can "
    "produce outliers that are entirely legitimate.",
    "The local analysis compares fine-detail occupancy with the document "
    "baseline; subtle noise differences below the configured pixel threshold "
    "are not detected.",
    "Global consistency indicators describe the whole image, cannot localise "
    "an edit, and change with scanning, resizing, re-compression and print "
    "quality.",
    "No reference document, EXIF metadata, OCR cross-check, font analysis or "
    "copy-move detection is used, so skilled or high-quality edits can remain "
    "undetected.",
    "Thresholds are configuration-dependent and every flagged region requires "
    "review by a qualified human before any decision is taken.",
)


def _assess_status(
    ela: ELAResult,
    local: LocalAnomalyResult,
    consistency: ConsistencyResult,
    config: TamperingConfig,
) -> AnalysisStatus:
    analysed_any = False
    signals = 0

    if ela.applicable:
        analysed_any = True
        ratio = ela.high_activity_ratio
        if ratio is not None and ratio >= config.ela_activity_threshold:
            signals += 1
    if local.analyzed:
        analysed_any = True
        if local.regions:
            signals += 1
    if consistency.indicators:
        analysed_any = True

    if not analysed_any:
        return AnalysisStatus.ANALYSIS_INCONCLUSIVE
    if signals:
        return AnalysisStatus.POTENTIAL_ANOMALIES
    if not ela.applicable and not local.analyzed:
        return AnalysisStatus.ANALYSIS_INCONCLUSIVE
    return AnalysisStatus.NO_SIGNIFICANT_ANOMALIES


def _collect_warnings(
    status: AnalysisStatus,
    ela: ELAResult,
    local: LocalAnomalyResult,
    info: ImageInfo,
    config: TamperingConfig,
) -> List[str]:
    warnings: List[str] = []

    if info.source_scale_factor is not None and abs(
        float(info.source_scale_factor) - 1.0
    ) > 1e-6:
        warnings.append(
            f"Analysis used the resized preprocessing output "
            f"(scale_factor={float(info.source_scale_factor):.3f}); resampling "
            "attenuates noise and JPEG block structure, so sensitivity is "
            "reduced."
        )
    if config.use_ela and not ela.applicable and ela.reason:
        warnings.append(f"ELA was not applied: {ela.reason}")
    if not config.use_ela:
        warnings.append("Error Level Analysis was disabled by configuration.")
    if not local.analyzed:
        detail = "; ".join(local.notes) if local.notes else "no detail available"
        warnings.append(f"Local anomaly analysis was not performed: {detail}")
    if not config.use_consistency:
        warnings.append("Image consistency analysis was disabled by configuration.")

    if status is AnalysisStatus.POTENTIAL_ANOMALIES:
        warnings.append(
            "At least one technique produced a signal. Signals are leads for "
            "human review, not evidence of manipulation."
        )
    elif status is AnalysisStatus.NO_SIGNIFICANT_ANOMALIES:
        warnings.append(
            "No configured technique produced a signal. This does not prove "
            "that the document is authentic or unaltered."
        )
    else:
        warnings.append(
            "Too few techniques produced usable output to draw even a cautious "
            "conclusion; the analysis is inconclusive."
        )
    return warnings


def _collect_indicators(
    ela: ELAResult,
    local: LocalAnomalyResult,
    consistency: ConsistencyResult,
) -> Dict[str, float]:
    indicators: Dict[str, float] = dict(consistency.indicators)
    if ela.applicable:
        if ela.mean is not None:
            indicators["ela_mean"] = float(ela.mean)
        if ela.std is not None:
            indicators["ela_std"] = float(ela.std)
        if ela.p95 is not None:
            indicators["ela_p95"] = float(ela.p95)
        if ela.maximum is not None:
            indicators["ela_max"] = float(ela.maximum)
        if ela.high_activity_ratio is not None:
            indicators["ela_high_activity_ratio"] = float(ela.high_activity_ratio)
        if ela.max_block_score is not None:
            indicators["ela_max_block_score"] = float(ela.max_block_score)
    indicators["local_anomaly_count"] = float(len(local.regions))
    indicators["local_anomaly_max_score"] = float(local.max_score)
    if local.median_occupancy is not None:
        indicators["local_median_occupancy"] = float(local.median_occupancy)
    return {key: float(value) for key, value in indicators.items()}


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------
class DocumentTamperingAnalyzer:
    """Validates an image and runs the three tampering techniques.

    ``analyze()`` raises ``TamperingError`` subclasses for expected input
    problems (like ``ImagePreprocessor.process_bytes``).  Use
    ``TamperingPipeline`` or ``analyze_tampering()`` for the structured
    ``status="error"`` envelope.

    The instance holds only configuration, so it can be shared across requests.
    """

    def __init__(self, config: Optional[TamperingConfig] = None) -> None:
        if config is not None and not isinstance(config, TamperingConfig):
            raise TamperingConfigError(
                "config must be a TamperingConfig instance."
            )
        self.config: TamperingConfig = config or TamperingConfig()

    def analyze(self, source: Any) -> TamperingResult:
        """Analyse any supported source and return a ``TamperingResult``."""
        started = time.perf_counter()
        document = _load(source, self.config)
        image = document.image
        info = document.info
        cfg = self.config

        ela = analyze_ela(
            image,
            cfg,
            source_format=info.source_format,
            scale_factor=info.source_scale_factor,
        )
        local = analyze_local_anomalies(image, cfg)
        consistency = analyze_consistency(image, cfg)

        status = _assess_status(ela, local, consistency, cfg)
        warnings = _collect_warnings(status, ela, local, info, cfg)
        warnings = list(document.upstream_warnings) + warnings
        indicators = _collect_indicators(ela, local, consistency)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        logger.debug(
            "Tampering analysis: %s, %dx%d, %s, %.1f ms",
            info.source_format or "unknown",
            info.width,
            info.height,
            status.value,
            elapsed_ms,
        )

        return TamperingResult(
            assessment=status,
            image_info=info,
            ela=ela,
            local_anomalies=local,
            consistency=consistency,
            indicators=indicators,
            warnings=warnings,
            limitations=list(_BASE_LIMITATIONS),
            elapsed_ms=elapsed_ms,
            config=cfg,
        )


class TamperingPipeline:
    """Run the analyzer and convert expected failures into an error result.

    Mirrors ``IdentityOCRPipeline``: ``TamperingError`` becomes
    ``status="error"`` with an ``ErrorInfo``, unexpected exceptions are logged
    and reported as ``unexpected_error``, while configuration errors and
    programming errors still raise.
    """

    def __init__(
        self,
        config: Optional[TamperingConfig] = None,
        analyzer: Optional[DocumentTamperingAnalyzer] = None,
    ) -> None:
        self.analyzer = analyzer or DocumentTamperingAnalyzer(config)

    def process(self, source: Any) -> TamperingAnalysisResult:
        try:
            result = self.analyzer.analyze(source)
        except TamperingConfigError:
            raise
        except TamperingError as exc:
            return TamperingAnalysisResult(
                status="error",
                error=ErrorInfo(exc.code, str(exc)),
            )
        except MemoryError:
            raise
        except Exception:
            logger.exception("Unexpected failure during tampering analysis")
            return TamperingAnalysisResult(
                status="error",
                error=ErrorInfo(
                    "unexpected_error",
                    "An unexpected error occurred during tampering analysis.",
                ),
            )

        return TamperingAnalysisResult(
            status="ok",
            result=result,
            warnings=list(result.warnings),
        )


def analyze_tampering(
    source: Any,
    config: Optional[TamperingConfig] = None,
    **overrides: Any,
) -> TamperingAnalysisResult:
    """Convenience entry point for API routes and other backend modules.

    ``overrides`` are applied on top of ``config`` (or the defaults), e.g.
    ``analyze_tampering(data, ela_quality=75)``.  Invalid overrides raise
    ``TamperingConfigError``.
    """
    effective = config
    if overrides:
        if effective is None:
            try:
                effective = TamperingConfig(**overrides)
            except TypeError as exc:
                raise TamperingConfigError(str(exc)) from exc
        else:
            try:
                effective = replace(effective, **overrides)
            except TypeError as exc:
                raise TamperingConfigError(str(exc)) from exc
    return TamperingPipeline(config=effective).process(source)