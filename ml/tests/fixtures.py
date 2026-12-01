"""Shared synthetic fixtures. No real identity data is used in tests."""

from __future__ import annotations

import csv
import hashlib
import json
import tarfile
from pathlib import Path

from PIL import Image

COUNTRIES = [
    "arabic",
    "chinese",
    "french",
    "indian",
    "persian",
    "portugal",
    "russian",
    "turkiye",
    "ukraine",
    "usa",
]

FAMILIES = ("bonafide", "digital_1", "digital_2")
DEVICES = ("huawei", "iphone15pro", "scan")


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 40), color).save(path, format="JPEG", quality=90)


def _write_json(path: Path, face_db: str, face_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "person_info": {"gender": "F", "face_id": face_id, "face_db": face_db},
        "regions": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def build_synthetic_tree(dataset_dir: Path) -> list[dict]:
    """Create a small two-identity training tree with nine images per identity."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    identities = [
        ("AMFD_Faces_Final", "NF-0001", "arabic"),
        ("facelab_london", "001_01", "usa"),
    ]
    for index, (face_db, face_id, country) in enumerate(identities):
        for family in FAMILIES:
            for device in DEVICES:
                if family == "bonafide":
                    rel = f"train/bonafide/{device}/{country}-{face_id}.jpg"
                    is_attack = False
                    attack_type = "none"
                else:
                    rel = f"train/attack/{family}/{device}/{country}-{face_id}.jpg"
                    is_attack = True
                    attack_type = "face_text"
                image_path = dataset_dir / rel
                _write_image(image_path, (40 + index * 20, 80, 120))
                _write_json(image_path.with_suffix(".json"), face_db, face_id)
                records.append(
                    {
                        "path": rel.replace("\\", "/"),
                        "is_attack": str(is_attack),
                        "attack_type": attack_type,
                    }
                )

    with open(dataset_dir / "train.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "is_attack", "attack_type"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    return records


def make_synthetic_archive(tmp_path: Path) -> Path:
    """Build a miniature FantasyID-shaped archive (train + test, no extraction)."""
    stage = tmp_path / "stage" / "FantasyID"
    build_synthetic_tree(stage)

    test_specs = [
        (
            "test/attack/digital_3/huawei/arabic-900_01.jpg",
            "AMFD_Faces_Final",
            "NF-0001",
            True,
            "text",
        ),
        (
            "test/attack/digital_3/huawei/usa-800_01.jpg",
            "HQ-WMCA-HFACE",
            "T-0001",
            True,
            "text",
        ),
        (
            "test/bonafide/scan/usa-800_02.jpg",
            "HQ-WMCA-HFACE",
            "T-0001",
            False,
            "none",
        ),
    ]
    test_records = []
    for rel, face_db, face_id, is_attack, attack_type in test_specs:
        image_path = stage / rel
        _write_image(image_path, (200, 180, 60))
        _write_json(image_path.with_suffix(".json"), face_db, face_id)
        test_records.append(
            {
                "path": rel,
                "is_attack": str(is_attack),
                "attack_type": attack_type,
            }
        )

    with open(stage / "test.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "is_attack", "attack_type"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(test_records)

    archive = tmp_path / "FantasyID.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(stage, arcname="FantasyID")
    return archive


def make_manifest_rows(groups: int = 211, images_per_group: int = 9) -> list[dict]:
    """Create typed manifest rows with the real dataset's group structure."""
    rows: list[dict] = []
    for group_index in range(groups):
        face_db = "AMFD_Faces_Final" if group_index % 2 == 0 else "facelab_london"
        face_id = f"ID-{group_index:04d}"
        group_id = f"{face_db}::{face_id}"
        country = COUNTRIES[group_index % len(COUNTRIES)]
        position = 0
        for family in FAMILIES:
            for device in DEVICES:
                if family == "bonafide":
                    rel = f"train/bonafide/{device}/{country}-{face_id}_01.jpg"
                else:
                    rel = f"train/attack/{family}/{device}/{country}-{face_id}_01.jpg"
                digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()
                rows.append(
                    {
                        "image_path": rel,
                        "json_path": rel[:-4] + ".json",
                        "split": "train",
                        "kind": "bonafide" if family == "bonafide" else "attack",
                        "family": family,
                        "device": device,
                        "is_attack": family != "bonafide",
                        "attack_type": "none" if family == "bonafide" else "face_text",
                        "face_db": face_db,
                        "face_id": face_id,
                        "gender": "F",
                        "country": country,
                        "width": 3200,
                        "height": 2000,
                        "sha256": digest,
                        "dhash": digest[:16],
                        "group_id": group_id,
                    }
                )
                position += 1
        if position != images_per_group:
            raise AssertionError("fixture produced an unexpected group size")
    return rows


def make_official_test_rows(train_rows: list[dict]) -> list[dict]:
    """Create official-test rows matching the verified composition."""
    rows: list[dict] = []
    train_ids = sorted({row["group_id"] for row in train_rows})
    devices = ("huawei", "iphone15", "iphone15pro", "scan")
    counter = 0

    def add(
        group_id: str,
        family: str,
        device: str,
        is_attack: bool,
        attack_type: str,
        face_db: str,
        face_id: str,
        in_train: bool,
    ) -> None:
        nonlocal counter
        counter += 1
        kind = "attack" if is_attack else "bonafide"
        if kind == "attack":
            rel = f"test/attack/{family}/{device}/usa-{face_id}-{counter}.jpg"
        else:
            rel = f"test/bonafide/{device}/usa-{face_id}-{counter}.jpg"
        digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()
        rows.append(
            {
                "image_path": rel,
                "json_path": rel[:-4] + ".json",
                "split": "test",
                "kind": kind,
                "family": family,
                "device": device,
                "is_attack": is_attack,
                "attack_type": attack_type,
                "face_db": face_db,
                "face_id": face_id,
                "gender": "F",
                "country": "usa",
                "width": 3200,
                "height": 2000,
                "sha256": digest,
                "dhash": digest[:16],
                "group_id": group_id,
                "in_official_train": in_train,
            }
        )

    # 211 overlapping identities: three digital_3 attack images each (633).
    for index, group_id in enumerate(train_ids):
        face_db, face_id = group_id.split("::", 1)
        for offset in range(3):
            add(
                group_id,
                "digital_3",
                devices[(index + offset) % len(devices)],
                True,
                "text",
                face_db,
                face_id,
                True,
            )

    # 151 test-only identities: 300 bonafide + 452 attacks (752).
    only_ids = [("HQ-WMCA-HFACE", f"T-{index:04d}") for index in range(151)]
    for index, (face_db, face_id) in enumerate(only_ids):
        group_id = f"{face_db}::{face_id}"
        count = 2 if index < 149 else 1
        for offset in range(count):
            add(
                group_id,
                "bonafide",
                devices[(index + offset) % len(devices)],
                False,
                "none",
                face_db,
                face_id,
                False,
            )

    attack_plan = [("digital_3", "text")] * 153
    attack_plan += [("facedancer", "face")] * 150
    attack_plan += [("textdiffuserft_bfei", "text")] * 149
    for index, (family, attack_type) in enumerate(attack_plan):
        face_db, face_id = only_ids[index % len(only_ids)]
        add(
            f"{face_db}::{face_id}",
            family,
            devices[index % len(devices)],
            True,
            attack_type,
            face_db,
            face_id,
            False,
        )

    rows.sort(key=lambda row: row["image_path"])
    return rows
