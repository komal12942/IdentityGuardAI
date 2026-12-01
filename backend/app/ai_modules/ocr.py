"""Module 2: OCR and identity-field extraction.

OCR reads characters; it does not establish document authenticity.
A format match is only a candidate and is not identity verification.

Layers:
- OCREngine: image -> raw text and word confidence (Tesseract)
- FieldParser: text -> candidate fields (pure Python; no image/OCR dependency)
- IdentityOCRPipeline: combines both layers and returns structured status

The module accepts NumPy arrays (3-channel arrays are assumed BGR, as in
OpenCV), Pillow images, image paths, image bytes, and preprocessing-result
objects/dicts containing an image attribute.
"""

from __future__ import annotations

import io
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    import pytesseract
except ImportError:  # Keep application startup possible if OCR is not installed.
    pytesseract = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)

OCR_NOTICE = (
    "OCR output only. Reading text from a document does not establish that "
    "the document is genuine; matching a field format is not verification."
)

DEFAULT_WINDOWS_TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

__all__ = [
    "OCR_NOTICE", "OCRError", "OCRInputError", "TesseractNotAvailableError",
    "OCRProcessingError", "OCRConfig", "OCRWord", "OCRLine", "OCRResult",
    "ParsedDate", "ExtractedField", "FieldExtractionResult", "ErrorInfo",
    "IdentityOCRResult", "FieldSpec", "DEFAULT_FIELD_SPECS", "prepare_image",
    "find_dates", "parse_date", "OCREngine", "FieldParser",
    "IdentityOCRPipeline", "process_document",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class OCRError(Exception):
    """Base class for expected OCR failures."""

    code = "ocr_error"


class OCRInputError(OCRError):
    """The supplied image is missing, malformed, or unsupported."""

    code = "invalid_input"


class TesseractNotAvailableError(OCRError):
    """The pytesseract package or Tesseract executable is unavailable."""

    code = "tesseract_not_available"


class OCRProcessingError(OCRError):
    """Tesseract ran but could not complete OCR successfully."""

    code = "ocr_processing_failed"


# ---------------------------------------------------------------------------
# Configuration and result objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OCRConfig:
    tesseract_cmd: Optional[str] = None
    lang: str = "eng"
    psm: int = 6
    oem: int = 3
    timeout_seconds: int = 60
    low_confidence_threshold: float = 60.0
    min_image_side: int = 16
    max_image_pixels: int = 50_000_000
    # Keys include the actual preprocessing outputs and common aliases.
    preprocessed_image_keys: tuple[str, ...] = (
        "thresholded", "binary", "denoised", "grayscale",
        "bgr", "color", "image", "processed_image",
        "preprocessed_image",
    )


@dataclass
class OCRWord:
    text: str
    confidence: float
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    line_index: int = 0


@dataclass
class OCRLine:
    text: str
    confidence: Optional[float]
    word_count: int


@dataclass
class OCRResult:
    raw_text: str
    lines: list[OCRLine] = field(default_factory=list)
    words: list[OCRWord] = field(default_factory=list)
    mean_confidence: Optional[float] = None
    word_count: int = 0
    low_confidence_word_ratio: Optional[float] = None
    language: str = "eng"
    tesseract_config: str = ""
    image_size: Optional[tuple[int, int]] = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedDate:
    raw: str
    iso: str
    ambiguous: bool
    start: int
    end: int


@dataclass
class ExtractedField:
    name: str
    value: str
    raw_value: str
    confidence: Optional[float]
    method: str
    label: Optional[str] = None
    line_index: Optional[int] = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FieldExtractionResult:
    fields: dict[str, ExtractedField] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    unassigned_dates: list[ExtractedField] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def get(self, name: str) -> Optional[ExtractedField]:
        return self.fields.get(name)

    def value(self, name: str) -> Optional[str]:
        item = self.fields.get(name)
        return item.value if item else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ErrorInfo:
    code: str
    message: str


@dataclass
class IdentityOCRResult:
    status: str  # "ok", "no_text", or "error"
    ocr: Optional[OCRResult] = None
    fields: Optional[FieldExtractionResult] = None
    warnings: list[str] = field(default_factory=list)
    error: Optional[ErrorInfo] = None
    notice: str = OCR_NOTICE

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Image input conversion
# ---------------------------------------------------------------------------

_DIRECT_TYPES = (np.ndarray, Image.Image, str, os.PathLike, bytes, bytearray)


def _get_value(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _upstream_warnings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [f"preprocessing: {value}"]
    try:
        return [f"preprocessing: {item}" for item in value]
    except TypeError:
        return []


def prepare_image(
    source: Any, config: Optional[OCRConfig] = None
) -> tuple[Image.Image, list[str]]:
    """Convert supported input to a Pillow L/RGB image."""
    cfg = config or OCRConfig()
    warnings: list[str] = []

    if source is None:
        raise OCRInputError("No image was provided.")

    if not isinstance(source, _DIRECT_TYPES):
        original = source
        source = None
        for key in cfg.preprocessed_image_keys:
            candidate = _get_value(original, key)
            if isinstance(candidate, (np.ndarray, Image.Image)):
                source = candidate
                warnings = _upstream_warnings(_get_value(original, "warnings"))
                break
        if source is None:
            supported = ", ".join(cfg.preprocessed_image_keys)
            raise OCRInputError(
                "Unsupported preprocessing result. Expected an image under "
                f"one of these attributes/keys: {supported}."
            )

    image = _to_pil(source)
    width, height = image.size

    if width <= 0 or height <= 0:
        raise OCRInputError("Image dimensions must be positive.")
    if min(width, height) < cfg.min_image_side:
        raise OCRInputError(
            f"Image is too small ({width}x{height}); minimum side is "
            f"{cfg.min_image_side}px."
        )
    if width * height > cfg.max_image_pixels:
        raise OCRInputError(
            f"Image is too large ({width}x{height}); limit is "
            f"{cfg.max_image_pixels} pixels."
        )

    return image, warnings


def _to_pil(source: Any) -> Image.Image:
    if isinstance(source, Image.Image):
        return _normalise_pil(source.copy())

    if isinstance(source, np.ndarray):
        return _array_to_pil(source)

    if isinstance(source, (bytes, bytearray)):
        if not source:
            raise OCRInputError("Image bytes are empty.")
        return _open_pil(io.BytesIO(bytes(source)))

    try:
        path = Path(source)
        exists = path.is_file()
    except (TypeError, ValueError, OSError) as exc:
        raise OCRInputError("Image path is invalid.") from exc

    if not exists:
        raise OCRInputError(f"Image file does not exist: {path}")
    return _open_pil(path)


def _open_pil(source: Any) -> Image.Image:
    try:
        with Image.open(source) as image:
            image.load()
            return _normalise_pil(image.copy())
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise OCRInputError("The supplied data is not a readable image.") from exc


def _normalise_pil(image: Image.Image) -> Image.Image:
    if image.mode in ("L", "RGB"):
        return image
    if image.mode == "1":
        return image.convert("L")
    if "A" in image.mode or image.mode == "P":
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _array_to_pil(array: np.ndarray) -> Image.Image:
    if array.size == 0:
        raise OCRInputError("Image array is empty.")
    if array.ndim not in (2, 3):
        raise OCRInputError("Image array must have two or three dimensions.")
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise OCRInputError("Image array must have 1, 3, or 4 channels.")

    data = _to_uint8(array)
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]

    if data.ndim == 2:
        return Image.fromarray(data)
    if data.shape[2] == 3:
        # OpenCV convention: BGR -> RGB.
        return Image.fromarray(np.ascontiguousarray(data[:, :, ::-1]))

    # OpenCV BGRA -> RGBA, then flatten transparency on white.
    rgba = np.ascontiguousarray(data[:, :, [2, 1, 0, 3]])
    return _normalise_pil(Image.fromarray(rgba, mode="RGBA"))


def _to_uint8(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if not np.issubdtype(array.dtype, np.number):
        raise OCRInputError(f"Unsupported image array dtype: {array.dtype}")

    if array.dtype == np.uint8:
        return array * 255 if array.max() == 1 else array

    values = np.nan_to_num(array.astype(np.float64))
    if values.size and values.min() >= 0 and values.max() <= 1:
        values = values * 255
    return np.clip(values, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Layer 1: Tesseract OCR engine
# ---------------------------------------------------------------------------

def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class OCREngine:
    """Defensive wrapper around pytesseract."""

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self.config = config or OCRConfig()

    @property
    def tesseract_config_string(self) -> str:
        return (
            f"--oem {self.config.oem} --psm {self.config.psm} "
            "-c preserve_interword_spaces=1"
        )

    def _configure_executable(self) -> None:
        if pytesseract is None:
            raise TesseractNotAvailableError(
                "pytesseract is not installed. Run: pip install pytesseract"
            )

        command = (
            self.config.tesseract_cmd
            or os.environ.get("TESSERACT_CMD")
            or (
                DEFAULT_WINDOWS_TESSERACT_PATH
                if os.path.isfile(DEFAULT_WINDOWS_TESSERACT_PATH)
                else None
            )
        )
        if command:
            pytesseract.pytesseract.tesseract_cmd = command

    def check_available(self) -> str:
        self._configure_executable()
        try:
            return str(pytesseract.get_tesseract_version())
        except Exception as exc:
            not_found = getattr(pytesseract, "TesseractNotFoundError", ())
            if not_found and isinstance(exc, not_found):
                raise TesseractNotAvailableError(
                    "Tesseract executable was not found. Install it or set "
                    "OCRConfig.tesseract_cmd / TESSERACT_CMD."
                ) from exc
            raise TesseractNotAvailableError(
                f"Could not run Tesseract: {exc}"
            ) from exc

    def extract_text(self, source: Any) -> OCRResult:
        image, warnings = prepare_image(source, self.config)

        pixels = np.asarray(image)
        if pixels.size == 0 or int(pixels.min()) == int(pixels.max()):
            warnings.append("Image is blank or has a uniform colour; OCR was skipped.")
            return OCRResult(
                raw_text="",
                language=self.config.lang,
                tesseract_config=self.tesseract_config_string,
                image_size=image.size,
                warnings=warnings,
            )

        data = self._run_tesseract(image)
        return self._build_result(data, warnings, image.size)

    def _run_tesseract(self, image: Image.Image) -> Mapping[str, Any]:
        self._configure_executable()
        try:
            return pytesseract.image_to_data(
                image,
                lang=self.config.lang,
                config=self.tesseract_config_string,
                output_type=pytesseract.Output.DICT,
                timeout=self.config.timeout_seconds,
            )
        except Exception as exc:
            not_found = getattr(pytesseract, "TesseractNotFoundError", ())
            tess_error = getattr(pytesseract, "TesseractError", ())
            if not_found and isinstance(exc, not_found):
                raise TesseractNotAvailableError(
                    "Tesseract executable was not found. Check its installation "
                    "or configure OCRConfig.tesseract_cmd."
                ) from exc
            if tess_error and isinstance(exc, tess_error):
                raise OCRProcessingError(f"Tesseract reported an error: {exc}") from exc
            if isinstance(exc, (RuntimeError, OSError)):
                raise OCRProcessingError(
                    f"Tesseract could not complete OCR: {exc}"
                ) from exc
            raise OCRProcessingError(
                f"Unexpected OCR engine failure: {exc}"
            ) from exc

    def _build_result(
        self,
        data: Mapping[str, Any],
        warnings: list[str],
        image_size: tuple[int, int],
    ) -> OCRResult:
        try:
            texts = data["text"]
            confidences = data["conf"]
            count = len(texts)
            block_nums = data.get("block_num", [0] * count)
            paragraph_nums = data.get("par_num", [0] * count)
            line_nums = data.get("line_num", list(range(count)))
            lefts = data.get("left", [0] * count)
            tops = data.get("top", [0] * count)
            widths = data.get("width", [0] * count)
            heights = data.get("height", [0] * count)

            grouped: dict[tuple[Any, Any, Any], list[OCRWord]] = {}
            words: list[OCRWord] = []

            for index, raw_text in enumerate(texts):
                word_text = str(raw_text or "").strip()
                confidence = _as_float(confidences[index])
                # Tesseract uses -1 for non-word/layout rows.
                if not word_text or confidence is None or confidence < 0:
                    continue

                key = (
                    block_nums[index],
                    paragraph_nums[index],
                    line_nums[index],
                )
                line_index = list(grouped).index(key) if key in grouped else len(grouped)
                word = OCRWord(
                    text=word_text,
                    confidence=round(confidence, 2),
                    left=int(lefts[index]),
                    top=int(tops[index]),
                    width=int(widths[index]),
                    height=int(heights[index]),
                    line_index=line_index,
                )
                words.append(word)
                grouped.setdefault(key, []).append(word)

        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise OCRProcessingError(
                "Tesseract returned output in an unexpected format."
            ) from exc

        lines: list[OCRLine] = []
        for line_words in grouped.values():
            lines.append(
                OCRLine(
                    text=" ".join(word.text for word in line_words),
                    confidence=round(
                        sum(word.confidence for word in line_words)
                        / len(line_words),
                        2,
                    ),
                    word_count=len(line_words),
                )
            )

        raw_text = "\n".join(line.text for line in lines)
        mean_confidence = None
        low_ratio = None

        if words:
            mean_confidence = round(
                sum(word.confidence for word in words) / len(words), 2
            )
            low_count = sum(
                word.confidence < self.config.low_confidence_threshold
                for word in words
            )
            low_ratio = round(low_count / len(words), 4)
            if mean_confidence < self.config.low_confidence_threshold:
                warnings.append(
                    "Mean OCR confidence is low; extracted text may be unreliable."
                )
        else:
            warnings.append("No text was detected in the image.")

        return OCRResult(
            raw_text=raw_text,
            lines=lines,
            words=words,
            mean_confidence=mean_confidence,
            word_count=len(words),
            low_confidence_word_ratio=low_ratio,
            language=self.config.lang,
            tesseract_config=self.tesseract_config_string,
            image_size=image_size,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Date parsing helpers
# ---------------------------------------------------------------------------

_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_ISO_DATE_RE = re.compile(
    r"(?<!\d)(\d{4})[/. -](\d{1,2})[/. -](\d{1,2})(?!\d)"
)
_NUMERIC_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?!\d)"
)
_DAY_MONTH_NAME_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?[\s,./-]+"
    r"([A-Za-z]{3,9})[\s,./-]+(\d{4})(?!\d)",
    re.IGNORECASE,
)
_MONTH_NAME_DAY_RE = re.compile(
    r"(?<![A-Za-z])([A-Za-z]{3,9})\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})(?!\d)",
    re.IGNORECASE,
)


def _month_number(token: str) -> Optional[int]:
    token = token.lower()
    if token == "sept":
        return 9
    if len(token) < 3:
        return None
    for month_number, month_name in enumerate(_MONTHS, start=1):
        if month_name.startswith(token):
            return month_number
    return None


def _make_iso(year: int, month: int, day: int) -> Optional[str]:
    if not 1900 <= year <= 2100:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def find_dates(text: str, day_first: bool = True) -> list[ParsedDate]:
    """Find valid four-digit-year dates. Numeric ambiguous dates are flagged."""
    found: list[ParsedDate] = []

    def add(match: re.Match, iso: Optional[str], ambiguous: bool = False) -> None:
        if iso is None:
            return
        start, end = match.span()
        if any(start < item.end and end > item.start for item in found):
            return
        found.append(
            ParsedDate(match.group(), iso, ambiguous, start, end)
        )

    for match in _ISO_DATE_RE.finditer(text):
        add(
            match,
            _make_iso(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            ),
        )

    for match in _NUMERIC_DATE_RE.finditer(text):
        first, second, year = (
            int(match.group(1)), int(match.group(2)), int(match.group(3))
        )
        ambiguous = False
        if first > 12 and second <= 12:
            day, month = first, second
        elif second > 12 and first <= 12:
            day, month = first, second
        elif first <= 12 and second <= 12:
            day, month = (
                (first, second) if day_first else (second, first)
            )
            ambiguous = first != second
        else:
            continue
        add(match, _make_iso(year, month, day), ambiguous)

    for match in _DAY_MONTH_NAME_RE.finditer(text):
        month = _month_number(match.group(2))
        if month:
            add(
                match,
                _make_iso(
                    int(match.group(3)), month, int(match.group(1))
                ),
            )

    for match in _MONTH_NAME_DAY_RE.finditer(text):
        month = _month_number(match.group(1))
        if month:
            add(
                match,
                _make_iso(
                    int(match.group(3)), month, int(match.group(2))
                ),
            )

    return sorted(found, key=lambda item: item.start)


def parse_date(text: str, day_first: bool = True) -> Optional[ParsedDate]:
    dates = find_dates(text, day_first)
    return dates[0] if dates else None


# ---------------------------------------------------------------------------
# Layer 2: text -> candidate fields
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str
    labels: tuple[str, ...]


DEFAULT_FIELD_SPECS = (
    FieldSpec("full_name", "name", (
        "full name", "name of holder", "name of the holder",
        "holder name", "cardholder name", "candidate name", "name",
    )),
    FieldSpec("father_name", "name", (
        "father's name", "fathers name", "father name",
        "son of", "daughter of", "s/o", "d/o",
    )),
    FieldSpec("mother_name", "name", (
        "mother's name", "mothers name", "mother name",
    )),
    FieldSpec("date_of_birth", "date", (
        "date of birth", "birth date", "birthdate", "d.o.b", "dob",
    )),
    FieldSpec("year_of_birth", "year", ("year of birth", "yob")),
    FieldSpec("gender", "gender", ("gender", "sex")),
    FieldSpec("document_number", "number", (
        "document number", "document no", "doc no", "doc number",
        "id number", "id no", "identity number", "identification number",
        "card number", "card no", "passport number", "passport no",
        "licence number", "license number", "licence no", "license no",
        "dl no", "aadhaar number", "aadhaar no", "aadhar number",
        "aadhar no", "permanent account number", "enrolment no",
        "uid", "pan", "number", "no",
    )),
    FieldSpec("issue_date", "date", (
        "date of issue", "issue date", "issued on",
    )),
    FieldSpec("expiry_date", "date", (
        "date of expiry", "expiry date", "expiration date",
        "expires on", "valid until", "valid upto", "valid till",
    )),
    FieldSpec("nationality", "plain", ("nationality", "citizenship")),
    FieldSpec("address", "address", (
        "residential address", "permanent address", "address",
    )),
)

_LABEL_SEPARATOR_REQUIRED = {"no", "uid", "pan"}
_AADHAAR_LIKE_RE = re.compile(
    r"(?<!\d)(?:\d{4}\s?){2}\d{4}(?!\d)"
)
_PAN_LIKE_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PASSPORT_LIKE_RE = re.compile(r"\b[A-Z]\d{7}\b")

# A date must never be reused as a document number ("Date of Birth:
# 01/01/1990" was previously read back as the document number of a card whose
# real number was DEMO-0001).  Dates are removed before any generic number
# candidate is taken, and a candidate that is itself a date is rejected.
_DATE_LIKE_RE = re.compile(
    r"(?<!\d)(?:\d{1,4}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}[/.-]\d{1,2}[/.-]\d{1,2})(?!\d)"
)
_GENERIC_NUMBER_RE = re.compile(r"[A-Z0-9][A-Z0-9/-]{3,19}")

# Text printed on the card itself (test fixtures, disclaimers, watermarks) is
# not part of an address, even when OCR places it directly under the label.
_BOILERPLATE_MARKERS = (
    "fixture", "test data", "not a real", "no real", "disclaimer",
    "specimen", "synthetic", "generated", "for testing", "this document",
    "watermark", "sample only", "not valid",
)

# OCR sometimes puts a graphic, photo placeholder or column header on the same
# line as the label ("PHOTO Document No: DEMO-0001").  Such a prefix is
# accepted only when it is short, contains no digits and no earlier label.
_LABEL_PREFIX_MAX_CHARS = 24
_LABEL_PREFIX_MAX_WORDS = 3

# OCR also misreads a character inside a long label ("Valid Until" came back
# as "Valid Untit" on the phone-camera sample).  A single-character tolerance
# is allowed for labels of at least eight letters, and only when the line has
# an explicit label separator; shorter labels must match exactly.
_FUZZY_MIN_LABEL_CHARS = 8
_FUZZY_MAX_DISTANCE = 1
_LABEL_VALUE_SPLIT_RE = re.compile(r"^\s*(?P<head>[^:#]{2,40}?)\s*[:#]\s*(?P<tail>.*)$")
_GENDER_RE = re.compile(r"\b(male|female|transgender|other|others)\b", re.I)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _clean_name(value: str) -> Optional[str]:
    cleaned = re.sub(r"[^A-Za-z\u00C0-\u024F.' -]", " ", value)
    cleaned = _clean_text(cleaned).strip(" .-'")
    letters = sum(character.isalpha() for character in cleaned)
    alphanumeric = sum(character.isalnum() for character in value)
    if letters < 2 or (
        alphanumeric and letters / alphanumeric < 0.7
    ):
        return None
    return cleaned


def _normalise_gender(value: str) -> Optional[str]:
    token = value.lower().strip()
    if token in ("male", "m"):
        return "male"
    if token in ("female", "f"):
        return "female"
    if token in ("transgender", "other", "others", "x", "third"):
        return "other"
    return None


def _is_number_candidate(token: str) -> bool:
    """Whether a token is a plausible document number, not a date or a word."""
    token = token.strip("/-")
    if not 4 <= len(token) <= 20:
        return False
    digits = sum(character.isdigit() for character in token)
    if digits == 0:
        return False
    if _DATE_LIKE_RE.fullmatch(token):
        return False
    if any(character.isalpha() for character in token):
        return True
    # A purely numeric number is only taken when it is long enough not to be a
    # day, month, year or short postal code that OCR left on its own line.
    return digits >= 6


def _is_plausible_label_prefix(prefix: str) -> bool:
    """Whether the text before a mid-line label is a harmless fragment."""
    text = prefix.strip(" \t,;|([{")
    if not text:
        return False
    if len(text) > _LABEL_PREFIX_MAX_CHARS:
        return False
    if any(character.isdigit() for character in text):
        return False
    if ":" in text:
        return False
    return len(text.split()) <= _LABEL_PREFIX_MAX_WORDS


def _looks_like_address_continuation(text: str) -> bool:
    """Whether a following line belongs to an address rather than to boilerplate."""
    cleaned = _clean_text(text)
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _BOILERPLATE_MARKERS):
        return False
    if ":" in cleaned:
        return False
    if len(cleaned) > 100:
        return False
    words = cleaned.split()
    if len(words) > 12:
        return False
    if cleaned.endswith(".") and len(words) > 3:
        return False
    return True


def _levenshtein(left: str, right: str) -> int:
    """Edit distance between two short strings (bounded use only)."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _extract_number(value: str) -> Optional[tuple[str, str]]:
    upper = value.upper()
    for hint, pattern in (
        ("aadhaar_like", _AADHAAR_LIKE_RE),
        ("pan_like", _PAN_LIKE_RE),
        ("passport_like", _PASSPORT_LIKE_RE),
    ):
        match = pattern.search(upper)
        if match:
            compact = re.sub(r"\s+", "", match.group())
            return compact, hint

    # Generic candidate: a contiguous alphanumeric token that is not a date.
    # This is a format candidate, not validation, and a date is never a
    # document number.
    without_dates = _DATE_LIKE_RE.sub(" ", upper)
    for token in _GENERIC_NUMBER_RE.findall(without_dates):
        if _is_number_candidate(token):
            return token.strip("/-"), "generic"
    return None


class FieldParser:
    """Extract optional candidate fields from OCR text using labels/patterns."""

    def __init__(
        self,
        specs: Sequence[FieldSpec] = DEFAULT_FIELD_SPECS,
        expected_fields: Sequence[str] = (
            "full_name", "date_of_birth", "document_number", "gender"
        ),
        day_first: bool = True,
        reference_date: Optional[date] = None,
    ) -> None:
        self.specs = tuple(specs)
        self.expected_fields = tuple(expected_fields)
        self.day_first = day_first
        self.reference_date = reference_date
        pairs = [
            (spec, label)
            for spec in self.specs
            for label in spec.labels
        ]
        pairs.sort(key=lambda pair: len(pair[1]), reverse=True)
        self._patterns = [
            (spec, label, self._compile_label(label))
            for spec, label in pairs
        ]
        self._search_patterns = [
            (spec, label, self._compile_search_label(label))
            for spec, label in pairs
        ]
        self._labels = [(spec, label) for spec, label in pairs]

    @staticmethod
    def _label_body(label: str) -> str:
        # OCR frequently drops the space inside a two-word label
        # ("DocumentNo"), so label words are separated leniently.
        body = r"\s*".join(re.escape(part) for part in label.split())
        return body.replace(r"\'", r"['’]?")

    @staticmethod
    def _label_separator(label: str) -> str:
        if label in _LABEL_SEPARATOR_REQUIRED:
            return r"\s*[:#.-]\s*"
        return r"(?:\s*[:#.-]\s*|\s+|$)"

    @classmethod
    def _compile_label(cls, label: str) -> re.Pattern:
        return re.compile(
            rf"^\s*(?P<label>{cls._label_body(label)})\b"
            rf"{cls._label_separator(label)}(?P<value>.*?)\s*$",
            re.IGNORECASE,
        )

    @classmethod
    def _compile_search_label(cls, label: str) -> re.Pattern:
        return re.compile(
            rf"(?<![A-Za-z0-9])(?P<label>{cls._label_body(label)})\b"
            rf"{cls._label_separator(label)}(?P<value>.*?)\s*$",
            re.IGNORECASE,
        )

    def _match_label(
        self, line: str
    ) -> Optional[tuple[FieldSpec, str, str]]:
        for spec, label, pattern in self._patterns:
            match = pattern.match(line)
            if match:
                return spec, match.group("label"), match.group("value")

        # A label that is not at the start of the line is still usable when the
        # text in front of it is a short, digit-free fragment.
        for spec, label, pattern in self._search_patterns:
            match = pattern.search(line)
            if not match:
                continue
            if not _is_plausible_label_prefix(line[: match.start()]):
                continue
            return spec, match.group("label"), match.group("value")

        return self._fuzzy_match_label(line)

    def _fuzzy_match_label(
        self, line: str
    ) -> Optional[tuple[FieldSpec, str, str]]:
        """Accept one misread character inside a long, explicitly separated label."""
        split = _LABEL_VALUE_SPLIT_RE.match(line)
        if not split:
            return None

        head = re.sub(r"[^A-Za-z]", "", split.group("head")).lower()
        if len(head) < _FUZZY_MIN_LABEL_CHARS:
            return None

        for spec, label in self._labels:
            target = re.sub(r"[^A-Za-z]", "", label).lower()
            if len(target) < _FUZZY_MIN_LABEL_CHARS:
                continue
            if abs(len(target) - len(head)) > _FUZZY_MAX_DISTANCE:
                continue
            if _levenshtein(head, target) <= _FUZZY_MAX_DISTANCE:
                return spec, label, split.group("tail")
        return None

    def parse(self, ocr: OCRResult) -> FieldExtractionResult:
        return self._parse_lines(
            [(line.text, line.confidence) for line in ocr.lines]
        )

    def parse_text(self, text: str) -> FieldExtractionResult:
        lines = [
            (line.strip(), None)
            for line in (text or "").splitlines()
            if line.strip()
        ]
        return self._parse_lines(lines)

    def _parse_lines(
        self, lines: Sequence[tuple[str, Optional[float]]]
    ) -> FieldExtractionResult:
        result = FieldExtractionResult()
        used_dates: set[tuple[int, str]] = set()
        labelled_lines: set[int] = set()

        for index, (line, confidence) in enumerate(lines):
            match = self._match_label(line)
            if not match:
                continue

            spec, label, raw_value = match
            source_line = index
            value = raw_value.strip()

            if not value and index + 1 < len(lines):
                next_line = lines[index + 1][0].strip()
                if next_line and not self._match_label(next_line):
                    value = next_line
                    source_line = index + 1
                    confidence = lines[index + 1][1]

            if spec.kind == "address":
                address_parts = [value] if value else []
                confidences = [confidence] if value else []
                for next_index in range(index + 1, min(index + 4, len(lines))):
                    next_text, next_conf = lines[next_index]
                    if not next_text.strip() or self._match_label(next_text):
                        break
                    if not _looks_like_address_continuation(next_text):
                        break
                    address_parts.append(next_text.strip())
                    confidences.append(next_conf)
                # Footer, fixture and disclaimer text is not part of the address
                address_parts = [
                    part for part in address_parts
                    if _looks_like_address_continuation(part)
                ]
                value = ", ".join(address_parts)
                if not value:
                    confidence = None
                known = [item for item in confidences if item is not None]
                confidence = (
                    round(sum(known) / len(known), 2) if known else None
                )

            item = self._interpret(
                spec, label, value, confidence, source_line
            )
            if item is None:
                if value:
                    result.warnings.append(
                        f"A value for the '{spec.name}' label could not be parsed."
                    )
                continue

            if spec.name in result.fields:
                result.warnings.append(
                    f"Multiple '{spec.name}' candidates found; kept the first."
                )
                continue

            result.fields[spec.name] = item
            labelled_lines.add(source_line)
            if spec.kind == "date":
                used_dates.add((source_line, item.value))

        if "document_number" not in result.fields:
            self._fallback_number(lines, result, labelled_lines)
        if "gender" not in result.fields:
            self._fallback_gender(lines, result)

        for index, (line, confidence) in enumerate(lines):
            for parsed in find_dates(line, self.day_first):
                if (index, parsed.iso) in used_dates:
                    continue
                result.unassigned_dates.append(
                    ExtractedField(
                        name="unlabeled_date",
                        value=parsed.iso,
                        raw_value=parsed.raw,
                        confidence=confidence,
                        method="pattern",
                        line_index=index,
                        metadata={"ambiguous_day_month": parsed.ambiguous},
                    )
                )

        result.missing = [
            name for name in self.expected_fields
            if name not in result.fields
        ]
        if not lines:
            result.warnings.append("No text was available to parse.")
        elif not result.fields:
            result.warnings.append(
                "No identity fields were recognised in the extracted text."
            )
        return result

    def _interpret(
        self,
        spec: FieldSpec,
        label: str,
        raw: str,
        confidence: Optional[float],
        line_index: int,
    ) -> Optional[ExtractedField]:
        raw = raw.strip()
        if not raw:
            return None

        warnings: list[str] = []
        metadata: dict[str, Any] = {}

        if spec.kind in ("name", "plain"):
            value = _clean_name(raw)
        elif spec.kind == "address":
            value = _clean_text(raw).strip(" ,")
        elif spec.kind == "gender":
            value = _normalise_gender(raw)
        elif spec.kind == "year":
            match = _YEAR_RE.search(raw)
            value = match.group() if match else None
        elif spec.kind == "number":
            extracted = _extract_number(raw)
            value = extracted[0] if extracted else None
            if extracted:
                metadata["format_hint"] = extracted[1]
                metadata["format_match_only"] = True
        elif spec.kind == "date":
            parsed = parse_date(raw, self.day_first)
            value = parsed.iso if parsed else None
            if parsed:
                raw = parsed.raw
                metadata["ambiguous_day_month"] = parsed.ambiguous
                if parsed.ambiguous:
                    warnings.append(
                        "Day/month order is ambiguous; configured order was assumed."
                    )
                if spec.name == "date_of_birth":
                    today = self.reference_date or date.today()
                    if date.fromisoformat(parsed.iso) > today:
                        warnings.append(
                            "Date of birth is in the future; possible OCR error."
                        )
        else:
            value = _clean_text(raw)

        if not value:
            return None

        return ExtractedField(
            name=spec.name,
            value=value,
            raw_value=raw,
            confidence=confidence,
            method="label",
            label=label,
            line_index=line_index,
            warnings=warnings,
            metadata=metadata,
        )

    def _fallback_number(
        self,
        lines: Sequence[tuple[str, Optional[float]]],
        result: FieldExtractionResult,
        skip_lines: Optional[set[int]] = None,
    ) -> None:
        skip = skip_lines or set()
        for index, (line, confidence) in enumerate(lines):
            # A line that already produced a labelled field (a date of birth,
            # for instance) is never reconsidered as the document number.
            if index in skip:
                continue
            if self._match_label(line):
                continue
            extracted = _extract_number(line)
            if not extracted:
                continue
            value, hint = extracted
            result.fields["document_number"] = ExtractedField(
                name="document_number",
                value=value,
                raw_value=value,
                confidence=confidence,
                method="pattern",
                line_index=index,
                metadata={
                    "format_hint": hint,
                    "format_match_only": True,
                },
            )
            return

    @staticmethod
    def _fallback_gender(
        lines: Sequence[tuple[str, Optional[float]]],
        result: FieldExtractionResult,
    ) -> None:
        for index, (line, confidence) in enumerate(lines):
            match = _GENDER_RE.search(line)
            if match:
                value = _normalise_gender(match.group())
                if value:
                    result.fields["gender"] = ExtractedField(
                        name="gender",
                        value=value,
                        raw_value=match.group(),
                        confidence=confidence,
                        method="pattern",
                        line_index=index,
                    )
                    return


# ---------------------------------------------------------------------------
# Layer 3: pipeline
# ---------------------------------------------------------------------------

class IdentityOCRPipeline:
    """Run OCR and parsing; return structured errors for expected failures."""

    def __init__(
        self,
        engine: Optional[OCREngine] = None,
        parser: Optional[FieldParser] = None,
        config: Optional[OCRConfig] = None,
    ) -> None:
        self.engine = engine or OCREngine(config)
        self.parser = parser or FieldParser()

    def process(self, source: Any) -> IdentityOCRResult:
        try:
            ocr_result = self.engine.extract_text(source)
        except OCRError as exc:
            return IdentityOCRResult(
                status="error",
                error=ErrorInfo(exc.code, str(exc)),
            )
        except Exception:
            logger.exception("Unexpected failure during OCR stage")
            return IdentityOCRResult(
                status="error",
                error=ErrorInfo(
                    "unexpected_error",
                    "An unexpected error occurred during OCR.",
                ),
            )

        try:
            fields = self.parser.parse(ocr_result)
        except Exception:
            logger.exception("Unexpected failure during field parsing")
            return IdentityOCRResult(
                status="error",
                ocr=ocr_result,
                warnings=list(ocr_result.warnings),
                error=ErrorInfo(
                    "field_parsing_failed",
                    "Text was read but field parsing failed.",
                ),
            )

        status = "ok" if ocr_result.raw_text.strip() else "no_text"
        return IdentityOCRResult(
            status=status,
            ocr=ocr_result,
            fields=fields,
            warnings=list(ocr_result.warnings) + list(fields.warnings),
        )


def process_document(
    source: Any, config: Optional[OCRConfig] = None
) -> IdentityOCRResult:
    """Convenience function for API routes and other backend modules."""
    return IdentityOCRPipeline(config=config).process(source)
