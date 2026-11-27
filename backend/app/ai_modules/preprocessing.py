"""
preprocessing.py
================
Image preprocessing module for the AI-Based Fake Identity and Document
Screening System (Module 1 of 7).

Purpose
-------
Takes the raw bytes of an uploaded identity-document image and produces:

  * a validated, orientation-corrected, size-normalised COLOUR image (BGR)
    for the face-matching and tampering-detection modules, and
  * grayscale / denoised / thresholded versions for the OCR module.

Pipeline
--------
  1. file size check              (before any decoding)
  2. open + format check          (content-based, via Pillow)
  3. pixel-count check            (header only, before pixel decoding)
  4. full decode                  (rejects truncated / corrupt files)
  5. EXIF orientation correction
  6. minimum dimension check      (on the oriented image)
  7. RGB conversion               (any transparency flattened onto white)
  8. resize                       (downscale if too large; optional upscale)
  9. grayscale conversion
 10. denoising                    (non-local means)
 11. thresholding                 (adaptive Gaussian or Otsu)

Image sizes reported in the result are always (width, height):
  original_size - as stored in the file, BEFORE EXIF orientation correction
  oriented_size - AFTER EXIF orientation correction, before resizing
  processed_size- AFTER resizing (the size of every returned array)

Error contract
--------------
  ImageValidationError (and subclasses)
      The input is unacceptable: empty, not an image, corrupt, truncated,
      disallowed format, too big, too small, too many pixels, or flagged by
      Pillow's decompression-bomb protection. Map these to HTTP 4xx.
  PreprocessingError
      An unexpected internal failure (an OpenCV error or any other unexpected
      exception in the transformation steps) on an image that passed
      validation. The original exception is kept as `__cause__`. Map this to
      HTTP 5xx.
  TypeError
      `data` is not bytes-like (programmer error).
  FileNotFoundError / OSError
      Only from `process_file` (path missing, not a regular file, unreadable).
  MemoryError
      Deliberately NOT translated; it signals a server resource problem.

Dependencies
------------
  * Pillow  - decoding, format detection, EXIF handling
  * NumPy   - array handling
  * OpenCV  - resize, grayscale, denoise, threshold

What this module does NOT do
----------------------------
It does not deskew, correct perspective, crop the document, assess blur or
glare or resolution quality, or judge authenticity. Upscaling (optional, off
by default) is plain interpolation: it enlarges pixels but recovers no lost
detail.

Thread-safety note
------------------
Decompression-bomb warnings are converted to errors using
`warnings.catch_warnings()`, which temporarily changes process-wide warning
filters (only for Pillow's DecompressionBombWarning category). This is brief,
but it is not strictly thread-safe under concurrent use.
"""

from __future__ import annotations

import contextlib
import io
import logging
import warnings as py_warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

__all__ = [
    "PreprocessingConfig",
    "PreprocessingResult",
    "ImagePreprocessor",
    "PreprocessingError",
    "ImageValidationError",
    "UnsupportedFormatError",
    "FileSizeError",
    "ImageDimensionError",
    "CorruptImageError",
    "preprocess_image",
]

# EXIF tag id for "Orientation". 1 = normal; 2-8 = stored flipped/rotated.
_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_NEEDS_CORRECTION = (2, 3, 4, 5, 6, 7, 8)

_VALID_THRESHOLD_METHODS = ("adaptive", "otsu")

# Image modes that carry per-pixel alpha.
_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class PreprocessingError(Exception):
    """Base class for all errors raised by this module."""


class ImageValidationError(PreprocessingError):
    """The input was rejected by validation (client-side problem)."""


class UnsupportedFormatError(ImageValidationError):
    """Image format is not in the allowed list."""


class FileSizeError(ImageValidationError):
    """File is larger than the configured limit."""


class ImageDimensionError(ImageValidationError):
    """Image is too small, has too many pixels, or tripped Pillow's
    decompression-bomb protection."""


class CorruptImageError(ImageValidationError):
    """File is empty, not an image, truncated or otherwise undecodable."""


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PreprocessingConfig:
    """
    All tunable limits and parameters in one place.

    Validation limits
    -----------------
    max_file_size_bytes : reject files larger than this (default 10 MB).
    allowed_formats     : Pillow format names accepted (case-insensitive).
    min_width/min_height: reject images smaller than this, measured AFTER
                          EXIF orientation correction.
    max_pixels          : reject images with more pixels (width*height) than
                          this, checked before pixel data is decoded.

    Resizing
    --------
    max_long_side        : downscale if the longer side exceeds this.
    upscale_small_images : if True, enlarge images whose longer side is below
                           `upscale_min_long_side`. OFF by default. Upscaling
                           is interpolation only: it does NOT restore detail
                           that the original image does not contain.
    upscale_min_long_side: target long side when upscaling is enabled.

    Denoising (cv2.fastNlMeansDenoising)
    ------------------------------------
    denoise_strength        : filter strength 'h'; higher removes more noise
                              but also more fine detail.
    denoise_template_window : odd patch size (OpenCV recommends 7).
    denoise_search_window   : odd search area size (OpenCV recommends 21).

    Thresholding
    ------------
    threshold_method    : "adaptive" (Gaussian) or "otsu".
    adaptive_block_size : odd neighbourhood size for adaptive thresholding.
    adaptive_c          : constant subtracted from the local mean.
    """

    max_file_size_bytes: int = 10 * 1024 * 1024
    allowed_formats: FrozenSet[str] = frozenset({"JPEG", "PNG", "WEBP", "BMP"})
    min_width: int = 300
    min_height: int = 300
    max_pixels: int = 50_000_000

    max_long_side: int = 2000
    upscale_small_images: bool = False
    upscale_min_long_side: int = 1000

    denoise_strength: float = 10.0
    denoise_template_window: int = 7
    denoise_search_window: int = 21

    threshold_method: str = "adaptive"
    adaptive_block_size: int = 31
    adaptive_c: int = 15

    def __post_init__(self) -> None:
        if isinstance(self.allowed_formats, str):
            raise ValueError(
                "allowed_formats must be a collection of format names, not a string."
            )
        # Normalise format names to upper case (frozen dataclass -> setattr).
        object.__setattr__(
            self,
            "allowed_formats",
            frozenset(str(f).upper() for f in self.allowed_formats),
        )

        if not self.allowed_formats:
            raise ValueError("allowed_formats must not be empty.")
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive.")
        if self.min_width <= 0 or self.min_height <= 0:
            raise ValueError("min_width and min_height must be positive.")
        if self.max_pixels <= 0:
            raise ValueError("max_pixels must be positive.")
        if self.max_long_side <= 0:
            raise ValueError("max_long_side must be positive.")
        if self.upscale_min_long_side <= 0:
            raise ValueError("upscale_min_long_side must be positive.")
        if self.upscale_small_images and self.upscale_min_long_side > self.max_long_side:
            raise ValueError(
                "upscale_min_long_side must not exceed max_long_side "
                "when upscale_small_images is enabled."
            )
        if self.denoise_strength <= 0:
            raise ValueError("denoise_strength must be positive.")
        for name in ("denoise_template_window", "denoise_search_window"):
            value = getattr(self, name)
            if value < 3 or value % 2 == 0:
                raise ValueError(f"{name} must be an odd integer >= 3.")
        if self.threshold_method not in _VALID_THRESHOLD_METHODS:
            raise ValueError(
                f"threshold_method must be one of {_VALID_THRESHOLD_METHODS}."
            )
        if self.adaptive_block_size < 3 or self.adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer >= 3.")


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------
@dataclass
class PreprocessingResult:
    """
    Output of the preprocessing pipeline.

    Image arrays (all uint8, all the same height/width = processed_size):
      color_bgr   - oriented, resized colour image, OpenCV BGR order
      grayscale   - grayscale version of color_bgr
      denoised    - grayscale after non-local-means denoising
      thresholded - binary (0/255) OCR-ready image, black text on white

    Sizes are (width, height) in pixels:
      original_size  - as stored in the file, before EXIF orientation
      oriented_size  - after EXIF orientation correction, before resizing
      processed_size - after resizing

    scale_factor = processed long side / oriented long side
    (1.0 = not resized; < 1 = downscaled; > 1 = upscaled).
    """

    color_bgr: np.ndarray = field(repr=False)
    grayscale: np.ndarray = field(repr=False)
    denoised: np.ndarray = field(repr=False)
    thresholded: np.ndarray = field(repr=False)

    original_size: Tuple[int, int]
    oriented_size: Tuple[int, int]
    processed_size: Tuple[int, int]
    source_format: str
    file_size_bytes: int
    exif_orientation: Optional[int]
    orientation_corrected: bool
    scale_factor: float
    threshold_method: str
    warnings: List[str] = field(default_factory=list)

    def to_metadata(self) -> Dict[str, Any]:
        """JSON-serialisable summary (no pixel data) for API responses/logs."""
        return {
            "original_size": list(self.original_size),
            "oriented_size": list(self.oriented_size),
            "processed_size": list(self.processed_size),
            "source_format": self.source_format,
            "file_size_bytes": self.file_size_bytes,
            "exif_orientation": self.exif_orientation,
            "orientation_corrected": self.orientation_corrected,
            "scale_factor": round(self.scale_factor, 4),
            "threshold_method": self.threshold_method,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _bomb_warnings_as_errors() -> Iterator[None]:
    """
    Pillow only *warns* (DecompressionBombWarning) for images between its
    MAX_IMAGE_PIXELS and 2x that value, and raises DecompressionBombError
    above 2x. Inside this context the warning is raised as an exception too,
    so both cases are handled the same way. Other warnings are untouched and
    the previous filters are restored on exit.
    """
    with py_warnings.catch_warnings():
        py_warnings.simplefilter("error", Image.DecompressionBombWarning)
        yield


def _decode_error(exc: BaseException, stage: str) -> ImageValidationError:
    """Translate any exception from Pillow's decode stage into a validation error."""
    if isinstance(exc, (Image.DecompressionBombError, Image.DecompressionBombWarning)):
        return ImageDimensionError(
            "Image exceeds Pillow's decompression-bomb pixel limit."
        )
    if isinstance(exc, UnidentifiedImageError):
        return CorruptImageError("File is not a recognisable image.")
    return CorruptImageError(
        f"Image could not be {stage} ({type(exc).__name__}: {exc})."
    )


# --------------------------------------------------------------------------
# Preprocessor
# --------------------------------------------------------------------------
class ImagePreprocessor:
    """
    Validates and preprocesses identity-document images.

    Usage
    -----
        preprocessor = ImagePreprocessor()
        result = preprocessor.process_bytes(uploaded_bytes)
        ocr_input = result.thresholded

    The instance holds only configuration, so it can be shared across requests.
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()

    # ----- public API -----------------------------------------------------
    def process_bytes(
        self, data: Union[bytes, bytearray, memoryview]
    ) -> PreprocessingResult:
        """
        Run the full pipeline on raw image bytes (e.g. `await upload.read()`).

        See the module docstring for the error contract.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes, bytearray or memoryview.")
        data = bytes(data)

        notes: List[str] = []

        self._validate_file_size(len(data))
        img, source_format = self._open_and_validate(data)
        original_size = img.size
        self._note_multi_frame(img, notes)

        img, exif_orientation, corrected = self._correct_orientation(img, notes)
        oriented_size = img.size
        self._validate_min_dimensions(oriented_size)

        rgb = self._to_rgb(img, notes)

        try:
            bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
            bgr, scale = self._resize(bgr, notes)
            gray = self._to_grayscale(bgr)
            denoised = self._denoise(gray)
            thresholded = self._threshold(denoised)
        except MemoryError:
            raise  # resource problem: never translated
        except PreprocessingError:
            raise  # already one of ours: preserve it unchanged
        except cv2.error as exc:
            raise PreprocessingError(f"OpenCV processing failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - last-resort safety net
            raise PreprocessingError(
                f"Unexpected error during image transformation "
                f"({type(exc).__name__}: {exc})."
            ) from exc

        height, width = bgr.shape[:2]
        logger.debug(
            "Preprocessed %s image: original %s, oriented %s, processed %s",
            source_format, original_size, oriented_size, (width, height),
        )

        return PreprocessingResult(
            color_bgr=bgr,
            grayscale=gray,
            denoised=denoised,
            thresholded=thresholded,
            original_size=original_size,
            oriented_size=oriented_size,
            processed_size=(width, height),
            source_format=source_format,
            file_size_bytes=len(data),
            exif_orientation=exif_orientation,
            orientation_corrected=corrected,
            scale_factor=scale,
            threshold_method=self.config.threshold_method,
            warnings=notes,
        )

    def process_file(self, path: Union[str, Path]) -> PreprocessingResult:
        """
        Convenience wrapper that reads an image from disk.

        The size is checked from file metadata BEFORE reading, so an oversized
        file is never loaded into memory (it is checked again after reading,
        in case the file changed in between).

        Raises FileNotFoundError if the path is not an existing regular file.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Not an existing file: {path}")
        self._validate_file_size(path.stat().st_size)
        return self.process_bytes(path.read_bytes())

    # ----- validation steps ----------------------------------------------
    def _validate_file_size(self, size: int) -> None:
        if size == 0:
            raise CorruptImageError("File is empty.")
        if size > self.config.max_file_size_bytes:
            raise FileSizeError(
                f"File is {size} bytes; the limit is "
                f"{self.config.max_file_size_bytes} bytes."
            )

    def _open_and_validate(self, data: bytes) -> Tuple[Image.Image, str]:
        """
        Open the image, check format and pixel count, then fully decode it.

        Every failure inside Pillow's decoders is translated into an
        ImageValidationError subclass, because decoders raise a wide variety
        of exception types (OSError, SyntaxError, ValueError, struct.error,
        IndexError, ...) on malformed input. MemoryError is re-raised.

        Returns (decoded PIL image, upper-case format name).
        """
        try:
            with _bomb_warnings_as_errors():
                img = Image.open(io.BytesIO(data))
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - untrusted input, see docstring
            raise _decode_error(exc, "opened") from exc

        fmt = (img.format or "").upper()
        if fmt not in self.config.allowed_formats:
            raise UnsupportedFormatError(
                f"Format '{fmt or 'unknown'}' is not allowed. "
                f"Allowed: {sorted(self.config.allowed_formats)}."
            )

        # Header-only check: no pixel data has been decoded yet.
        width, height = img.size
        if width * height > self.config.max_pixels:
            raise ImageDimensionError(
                f"Image has {width * height} pixels; the limit is "
                f"{self.config.max_pixels}."
            )

        try:
            with _bomb_warnings_as_errors():
                img.load()  # raises on truncated / corrupt data
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - untrusted input
            raise _decode_error(exc, "decoded") from exc

        return img, fmt

    def _validate_min_dimensions(self, size: Tuple[int, int]) -> None:
        width, height = size
        if width < self.config.min_width or height < self.config.min_height:
            raise ImageDimensionError(
                f"Image is {width}x{height} after orientation correction; "
                f"minimum is {self.config.min_width}x{self.config.min_height}."
            )

    # ----- transformation steps ------------------------------------------
    @staticmethod
    def _note_multi_frame(img: Image.Image, notes: List[str]) -> None:
        """Record a warning if the file has several frames (only the first is used)."""
        try:
            n_frames = int(getattr(img, "n_frames", 1))
        except Exception:  # noqa: BLE001 - informational only
            return
        if n_frames > 1:
            notes.append(
                f"Image has {n_frames} frames; only the first frame was processed."
            )

    @staticmethod
    def _correct_orientation(
        img: Image.Image, notes: List[str]
    ) -> Tuple[Image.Image, Optional[int], bool]:
        """
        Apply EXIF orientation so the image is upright.

        Problems with EXIF data are never a reason to reject the image: it is
        kept as-is and a warning is recorded. Returns
        (image, valid EXIF orientation or None, whether a correction was applied).
        """
        orientation: Optional[int] = None
        corrected = False
        try:
            raw = img.getexif().get(_EXIF_ORIENTATION_TAG)
            if raw is not None:
                if isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= 8:
                    orientation = raw
                else:
                    notes.append(f"Ignored invalid EXIF orientation value {raw!r}.")
            if orientation in _EXIF_NEEDS_CORRECTION:
                img = ImageOps.exif_transpose(img)
                corrected = True
                notes.append(f"EXIF orientation {orientation} was applied.")
        except Exception as exc:  # noqa: BLE001 - EXIF parsing can fail in many ways
            corrected = False
            notes.append(
                f"EXIF data could not be processed; orientation not corrected "
                f"({type(exc).__name__})."
            )
        return img, orientation, corrected

    @staticmethod
    def _to_rgb(img: Image.Image, notes: List[str]) -> Image.Image:
        """
        Convert to RGB, flattening any transparency onto a white background.

        Transparency can be a real alpha channel (RGBA, LA, PA), a palette
        entry (mode P with info['transparency']) or a colour key (mode RGB/L
        with info['transparency']); all are handled.
        """
        has_transparency = img.mode in _ALPHA_MODES or "transparency" in img.info
        try:
            if has_transparency:
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                notes.append("Transparency was flattened onto a white background.")
                return Image.alpha_composite(background, rgba).convert("RGB")
            return img.convert("RGB")
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - unusual modes/malformed data
            raise CorruptImageError(
                f"Image could not be converted to RGB ({type(exc).__name__}: {exc})."
            ) from exc

    def _resize(
        self, bgr: np.ndarray, notes: List[str]
    ) -> Tuple[np.ndarray, float]:
        """
        Downscale if the long side exceeds max_long_side; optionally upscale
        if it is below upscale_min_long_side. Aspect ratio is preserved.
        Returns (image, scale_factor).
        """
        height, width = bgr.shape[:2]
        long_side = max(height, width)
        cfg = self.config

        if long_side > cfg.max_long_side:
            scale = cfg.max_long_side / long_side
            interpolation = cv2.INTER_AREA  # suited to shrinking
            notes.append(f"Image downscaled by factor {scale:.3f}.")
        elif cfg.upscale_small_images and long_side < cfg.upscale_min_long_side:
            scale = cfg.upscale_min_long_side / long_side
            interpolation = cv2.INTER_CUBIC
            notes.append(
                f"Image upscaled by factor {scale:.3f} (interpolation only; "
                f"no lost detail is recovered)."
            )
        else:
            return bgr, 1.0

        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return cv2.resize(bgr, (new_w, new_h), interpolation=interpolation), scale

    @staticmethod
    def _to_grayscale(bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def _denoise(self, gray: np.ndarray) -> np.ndarray:
        """Non-local means denoising. The slowest step of the pipeline."""
        cfg = self.config
        return cv2.fastNlMeansDenoising(
            gray,
            None,
            h=cfg.denoise_strength,
            templateWindowSize=cfg.denoise_template_window,
            searchWindowSize=cfg.denoise_search_window,
        )

    def _threshold(self, gray: np.ndarray) -> np.ndarray:
        """Binarise to 0/255 with dark text on a white background."""
        cfg = self.config
        if cfg.threshold_method == "otsu":
            _, binary = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            return binary
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            cfg.adaptive_block_size,
            cfg.adaptive_c,
        )


# --------------------------------------------------------------------------
# Module-level convenience function
# --------------------------------------------------------------------------
def preprocess_image(
    data: Union[bytes, bytearray, memoryview],
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessingResult:
    """Shortcut: preprocess raw image bytes with the given (or default) config."""
    return ImagePreprocessor(config).process_bytes(data)