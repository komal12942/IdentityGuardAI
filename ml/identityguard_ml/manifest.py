"""Dataset extraction, annotation parsing and manifest generation."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import tarfile
from pathlib import Path

from PIL import Image

from . import config
from .utils import (
    format_bool,
    normalize_rel_path,
    parse_bool,
    sha256_bytes,
    sha256_file,
    write_text_atomic,
)

EXPECTED_KINDS = {"bonafide", "attack"}


# ---------------------------------------------------------------------------
# Archive access
# ---------------------------------------------------------------------------
def _archive_member_matches(name: str) -> bool:
    return name == config.TRAIN_CSV_MEMBER or name.startswith(config.TRAIN_DIR_MEMBER)


def extract_train_tree(
    archive_path: Path | str | None = None,
    dataset_dir: Path | str | None = None,
    log=None,
) -> dict:
    """Extract only the official training tree (images + JSON) and train.csv.

    Extraction is resumable: files already present with the expected size are
    skipped. The official test images are never written to disk in Stage 1.
    """
    archive_path = Path(archive_path or config.ARCHIVE_PATH)
    dataset_dir = Path(dataset_dir or config.DATASET_DIR)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    dataset_dir.mkdir(parents=True, exist_ok=True)
    members = extracted = skipped = 0

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not _archive_member_matches(member.name):
                continue
            members += 1
            if member.name == config.TRAIN_CSV_MEMBER:
                rel = "train.csv"
            else:
                rel = member.name[len(config.ARCHIVE_ROOT) + 1 :]
            dest = dataset_dir / rel
            if dest.is_file() and dest.stat().st_size == member.size:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:  # pragma: no cover - defensive
                raise IOError(f"Unable to read archive member: {member.name}")
            tmp = dest.with_name(dest.name + ".tmp")
            with open(tmp, "wb") as handle:
                shutil.copyfileobj(source, handle)
            os.replace(tmp, dest)
            extracted += 1

    result = {"members": members, "extracted": extracted, "skipped": skipped}
    if log is not None:
        log(
            "extracted {extracted} file(s), skipped {skipped} existing, "
            "{members} member(s) seen".format(**result)
        )
    return result


def _read_csv_member(archive_path: Path, member_name: str) -> list[dict]:
    with tarfile.open(archive_path, "r:gz") as tar:
        member = tar.getmember(member_name)
        handle = tar.extractfile(member)
        if handle is None:  # pragma: no cover - defensive
            raise IOError(f"Unable to read archive member: {member_name}")
        payload = handle.read()
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------
def parse_image_path(rel_path: str) -> dict:
    """Derive split/kind/family/device from an image path.

    Examples:
        train/attack/digital_1/huawei/arabic-003_03.jpg
        train/bonafide/huawei/arabic-003_03.jpg
    """
    rel = normalize_rel_path(rel_path)
    parts = rel.split("/")
    if len(parts) < 3:
        raise ValueError(f"Unexpected image path: {rel_path!r}")
    split, kind = parts[0], parts[1]
    if kind == "attack":
        if len(parts) < 4:
            raise ValueError(f"Attack image path is too shallow: {rel_path!r}")
        family, device = parts[2], parts[3]
    elif kind == "bonafide":
        family, device = "bonafide", parts[2]
    else:
        raise ValueError(f"Unexpected image kind {kind!r} in {rel_path!r}")
    return {"split": split, "kind": kind, "family": family, "device": device}


def country_from_stem(stem: str) -> str:
    return stem.split("-", 1)[0] if "-" in stem else stem


def _person_info(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    info = payload.get("person_info") or {}
    if not isinstance(info, dict):
        raise ValueError(f"Invalid person_info in {json_path}")
    return info


def _dhash_and_size(image: Image.Image) -> tuple[str, int, int]:
    width, height = image.size
    try:
        image.draft("L", (9, 8))
    except Exception:  # pragma: no cover - format dependent, safe to ignore
        pass
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    if len(pixels) != 72:  # pragma: no cover - defensive
        raise ValueError("Unexpected grayscale buffer size for dHash")
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[base + col] > pixels[base + col + 1] else 0)
    return f"{bits:016x}", width, height


def image_fingerprint(path: Path | str) -> tuple[str, int, int, str]:
    path = Path(path)
    digest = sha256_file(path)
    with Image.open(path) as image:
        dhash, width, height = _dhash_and_size(image)
    return digest, width, height, dhash


def fingerprint_bytes(data: bytes) -> tuple[str, int, int, str]:
    digest = sha256_bytes(data)
    with Image.open(io.BytesIO(data)) as image:
        dhash, width, height = _dhash_and_size(image)
    return digest, width, height, dhash


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------
def _identity(face_db: str, face_id: str) -> str:
    return f"{face_db}::{face_id}"


def build_train_rows(dataset_dir: Path | str | None = None) -> list[dict]:
    """Parse the extracted official training tree into typed manifest rows."""
    dataset_dir = Path(dataset_dir or config.DATASET_DIR)
    csv_path = dataset_dir / "train.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"train.csv not found: {csv_path}")

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))

    rows: list[dict] = []
    for record in records:
        rel = normalize_rel_path(record.get("path", ""))
        if not rel:
            raise ValueError(f"Empty image path in {csv_path}")
        image_path = dataset_dir / rel
        json_rel = Path(rel).with_suffix(".json").as_posix()
        json_path = dataset_dir / json_rel
        if not image_path.is_file():
            raise FileNotFoundError(f"Image listed in train.csv is missing: {image_path}")
        if not json_path.is_file():
            raise FileNotFoundError(f"Annotation JSON is missing: {json_path}")

        parts = parse_image_path(rel)
        info = _person_info(json_path)
        face_db = str(info.get("face_db") or "").strip()
        face_id = str(info.get("face_id") or "").strip()
        if not face_db or not face_id:
            raise ValueError(f"Missing identity metadata in {json_path}")

        is_attack = parse_bool(record.get("is_attack", ""))
        attack_type = str(record.get("attack_type", "")).strip()
        digest, width, height, dhash = image_fingerprint(image_path)
        stem = Path(rel).stem

        rows.append(
            {
                "image_path": rel,
                "json_path": json_rel,
                "split": parts["split"],
                "kind": parts["kind"],
                "family": parts["family"],
                "device": parts["device"],
                "is_attack": is_attack,
                "attack_type": attack_type,
                "face_db": face_db,
                "face_id": face_id,
                "gender": str(info.get("gender") or "").strip(),
                "country": country_from_stem(stem),
                "width": width,
                "height": height,
                "sha256": digest,
                "dhash": dhash,
                "group_id": _identity(face_db, face_id),
            }
        )

    rows.sort(key=lambda row: row["image_path"])
    return rows


def build_official_test_rows(
    archive_path: Path | str | None = None,
    train_group_ids: set[str] | None = None,
    compute_fingerprints: bool = True,
) -> list[dict]:
    """Build metadata rows for the official test set without extracting images.

    Image bytes are streamed from the archive so SHA-256 and dHash can be
    recorded for leak diagnostics; nothing is written to ``datasets/``.
    """
    archive_path = Path(archive_path or config.ARCHIVE_PATH)
    train_group_ids = set(train_group_ids or ())

    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    csv_records = _read_csv_member(archive_path, config.TEST_CSV_MEMBER)
    csv_by_path: dict[str, dict] = {}
    for record in csv_records:
        rel = normalize_rel_path(record.get("path", ""))
        if not rel:
            raise ValueError("Empty image path in official test.csv")
        csv_by_path[rel] = record

    json_by_stem: dict[str, bytes] = {}
    image_rows: list[dict] = []

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(config.TEST_DIR_MEMBER):
                continue
            lower = member.name.lower()
            if lower.endswith(".json"):
                handle = tar.extractfile(member)
                if handle is None:  # pragma: no cover - defensive
                    raise IOError(f"Unable to read archive member: {member.name}")
                json_by_stem[
                    normalize_rel_path(member.name.rsplit(".", 1)[0])
                ] = handle.read()
            elif lower.endswith((".jpg", ".jpeg", ".png")):
                handle = tar.extractfile(member)
                if handle is None:  # pragma: no cover - defensive
                    raise IOError(f"Unable to read archive member: {member.name}")
                data = handle.read()
                rel = normalize_rel_path(member.name)
                if compute_fingerprints:
                    digest, width, height, dhash = fingerprint_bytes(data)
                else:
                    digest, dhash = "", ""
                    with Image.open(io.BytesIO(data)) as image:
                        width, height = image.size
                image_rows.append(
                    {
                        "image_path": rel,
                        "sha256": digest,
                        "dhash": dhash,
                        "width": width,
                        "height": height,
                    }
                )

    image_paths = {row["image_path"] for row in image_rows}
    if image_paths != set(csv_by_path):
        missing_from_csv = sorted(image_paths - set(csv_by_path))[:5]
        missing_from_archive = sorted(set(csv_by_path) - image_paths)[:5]
        raise ValueError(
            "Official test image/CSV mismatch: "
            f"csv_only={missing_from_archive}, archive_only={missing_from_csv}"
        )

    rows: list[dict] = []
    for base in image_rows:
        rel = base["image_path"]
        record = csv_by_path[rel]
        json_rel = Path(rel).with_suffix(".json").as_posix()
        payload = json_by_stem.get(json_rel.rsplit(".", 1)[0])
        if payload is None:
            raise FileNotFoundError(f"Annotation JSON is missing from archive: {json_rel}")
        info = json.loads(payload.decode("utf-8")).get("person_info") or {}
        face_db = str(info.get("face_db") or "").strip()
        face_id = str(info.get("face_id") or "").strip()
        if not face_db or not face_id:
            raise ValueError(f"Missing identity metadata in {json_rel}")

        parts = parse_image_path(rel)
        group_id = _identity(face_db, face_id)
        rows.append(
            {
                "image_path": rel,
                "json_path": json_rel,
                "split": parts["split"],
                "kind": parts["kind"],
                "family": parts["family"],
                "device": parts["device"],
                "is_attack": parse_bool(record.get("is_attack", "")),
                "attack_type": str(record.get("attack_type", "")).strip(),
                "face_db": face_db,
                "face_id": face_id,
                "gender": str(info.get("gender") or "").strip(),
                "country": country_from_stem(Path(rel).stem),
                "width": base["width"],
                "height": base["height"],
                "sha256": base["sha256"],
                "dhash": base["dhash"],
                "group_id": group_id,
                "in_official_train": group_id in train_group_ids,
            }
        )

    rows.sort(key=lambda row: row["image_path"])
    return rows


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------
def _format_value(value) -> str:
    if isinstance(value, bool):
        return format_bool(value)
    if value is None:
        return ""
    return str(value)


def write_manifest_csv(path: Path | str, rows: list[dict], columns: list[str]) -> str:
    """Write a deterministic CSV manifest and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format_value(row.get(column, "")) for column in columns})
    os.replace(tmp, path)
    return sha256_file(path)


def load_manifest_csv(path: Path | str) -> list[dict]:
    """Load a manifest CSV back into typed rows."""
    path = Path(path)
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            row = dict(record)
            row["is_attack"] = parse_bool(row["is_attack"])
            row["width"] = int(row["width"])
            row["height"] = int(row["height"])
            if "in_official_train" in row:
                row["in_official_train"] = parse_bool(row["in_official_train"])
            rows.append(row)
    return rows
