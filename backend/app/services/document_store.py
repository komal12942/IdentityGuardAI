"""Storage for the uploaded original of a screening record.

The analysis modules work from the uploaded bytes.  Without keeping those bytes
the Screening Results page can only guess which image belongs to a record,
which is exactly how a record ended up showing another record's picture.  The
original is therefore written next to its ``documents`` row, keyed by the
owning user id and the document id, and a preview is always resolved from that
row.  No file name is stored, guessed, or hard-coded anywhere.

Set ``IDENTITYGUARD_UPLOAD_DIR`` to use another directory (the tests point it
at a temporary folder); the default is ``backend/uploads``.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Pillow format name -> (suffix, media type).  Only formats the preprocessing
# module already accepts can be stored.
_FORMATS: Dict[str, Tuple[str, str]] = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
    "BMP": (".bmp", "image/bmp"),
}

BASE_NAME = "original"


def upload_root() -> Path:
    """Directory that holds every stored upload."""
    configured = os.environ.get("IDENTITYGUARD_UPLOAD_DIR")

    if configured:
        return Path(configured).expanduser()

    return Path(__file__).resolve().parents[2] / "uploads"


def _record_dir(user_id: int, document_id: int) -> Path:
    return upload_root() / f"user-{int(user_id)}" / f"document-{int(document_id)}"


def detected_format(data: bytes) -> Optional[str]:
    """Pillow's format name for the bytes, or ``None`` when they are not an image."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            name = (image.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError):
        return None

    return name or None


def save_document_image(
    user_id: int, document_id: int, data: bytes
) -> Optional[dict]:
    """Keep the uploaded original for one document row.

    Returns metadata about the stored file, or ``None`` when the bytes are not
    an image format the project supports (the screening still runs; it simply
    has no stored preview).
    """
    if not data:
        return None

    image_format = detected_format(data)
    suffix, media_type = _FORMATS.get(image_format or "", ("", ""))

    if not suffix:
        logger.warning(
            "Document %s was not stored: unsupported image format %r",
            document_id,
            image_format,
        )
        return None

    directory = _record_dir(user_id, document_id)

    try:
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{BASE_NAME}{suffix}"
        path.write_bytes(data)
    except OSError:
        logger.exception(
            "Could not store the uploaded image for document %s", document_id
        )
        return None

    return {
        "path": path,
        "media_type": media_type,
        "format": image_format,
        "size": len(data),
    }


def find_document_image(
    user_id: int, document_id: int
) -> Optional[Tuple[Path, str]]:
    """``(path, media_type)`` of the stored original, or ``None``."""
    directory = _record_dir(user_id, document_id)

    for suffix, media_type in _FORMATS.values():
        candidate = directory / f"{BASE_NAME}{suffix}"

        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate, media_type
        except OSError:
            continue

    return None


def remove_document_image(user_id: int, document_id: int) -> None:
    """Delete the stored original of one document row, if any."""
    directory = _record_dir(user_id, document_id)

    if directory.is_dir():
        shutil.rmtree(directory, ignore_errors=True)
